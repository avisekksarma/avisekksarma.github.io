---
layout: post
title: "Databases Part 3, Production"
date: 2026-05-13
categories: [Tech, databases, backend, series]
tags: [databases, backend, systems, sql]
series: "Databases"
series_part: 3
description: "Dead rows and vacuum, pagination, changing a table that is in use, partitions, replicas, and what to check when Postgres is slow."
---

This is the last of three posts. [Part 1](/blog/2026/database-skills-part-1-foundations/) designed the tables of a small shop, and [Part 2](/blog/2026/database-skills-part-2-internals/) filled them with a million orders and made the queries fast. This one is about things that only cause trouble once a table is large and in use all day. The timings are from the same setup as in part 2, Postgres 18 on a laptop.

## Updating a row leaves the old one behind

When you update a row, Postgres doesn't change it. It writes a new version and keeps the old one. Every version has two hidden columns. `xmin` is the number of the transaction that created it, and `xmax` is the one that replaced or deleted it.

<figure class="fig" markdown="0">{% include figures/row-versions.svg %}</figure>

This is why reading and writing don't block each other. Someone who started reading before transaction 200 committed still sees 1000, because that row is still there.

The price is that old versions pile up. Take a table with 100,000 rows that is 3.5 MB on disk, and update every row five times. It is then 21 MB, because it held six versions of each row and 6 × 3.5 is 21. A query that reads the whole table has to go through all of it.

Cleaning up is the job of `VACUUM`. It finds versions that nobody can see any more and marks their space as free. After a vacuum that table was still 21 MB, since the space stays with the table. But updating every row once more didn't make it grow, because the new versions went into the free space.

Postgres runs this by itself. By default autovacuum cleans a table when the dead rows reach 20% of the table plus 50. For our orders that is after about 200,000 updates. On a much bigger table it means a long wait and then a lot of work, so there you lower the percentage.

```sql
ALTER TABLE orders SET (autovacuum_vacuum_scale_factor = 0.02);
```

Vacuum can't remove a version that some open transaction might still need. One transaction that is left open for hours stops the cleanup for that whole time.

## Reading only the index

In part 2, an index lookup had two steps. Postgres found the entry in the index and then fetched the row from the table. If the index already has every column the query needs, it can skip the second step.

```sql
CREATE INDEX users_email_name_idx
    ON users (email) INCLUDE (full_name);

SELECT full_name FROM users WHERE email = 'user500@example.com';
```

The plan now says `Index Only Scan`. `INCLUDE` adds a column to the index without sorting by it.

There is a catch, which comes from the row versions. The index doesn't know which versions are current. Vacuum keeps a list of pages where every row is visible to everyone, and only for those can Postgres skip the table. The plan shows this as `Heap Fetches`. It was 0 right after a vacuum. After an update to that user it was 2, and Postgres went to the table again. So this works best for tables that don't change much.

## Pagination

The simplest way to get page 500 with 20 orders on each page is to skip the 499 pages before it, which is 499 × 20 = 9,980 rows.

```sql
SELECT * FROM orders
ORDER BY created_at DESC, id DESC
LIMIT 20 OFFSET 9980;
```

`OFFSET` can't jump. Postgres reads those 9,980 rows and throws them away.

<figure class="fig" markdown="0">{% include figures/offset-vs-cursor.svg %}</figure>

With an index on `(created_at, id)`, this still took only 0.6 ms. Skipping 900,000 rows took 56 ms. So for a list where people look at the first few pages, `OFFSET` is fine. It becomes a problem when something goes through the whole list, like an export or a crawler, because every page is slower than the one before.

There is another problem that has nothing to do with speed. If a new order comes in while someone is on page 1, everything moves down by one, and they see the last order of page 1 again at the top of page 2.

Both go away if you remember the last row you showed and ask for the rows after it.

```sql
SELECT * FROM orders
WHERE (created_at, id) < ('2025-02-04 17:20:00+00', 100000)
ORDER BY created_at DESC, id DESC
LIMIT 20;
```

Postgres finds that spot through the index and reads 20 rows from there. Near the same place where `OFFSET` took 56 ms, this took less than 0.01 ms. The `id` is there because two orders can have the same time, and without it you could skip one. What you lose is the ability to jump straight to page 47.

## Changing a table that is in use

Almost every `ALTER TABLE` needs a lock that keeps everyone else out, even readers. For most changes that is only for a moment. The trouble is getting the lock.

<figure class="fig" markdown="0">{% include figures/lock-queue.svg %}</figure>

If a slow query is running on the table, `ALTER TABLE` has to wait for it. And every query that comes after the `ALTER TABLE` waits behind it, even simple reads. A change that takes 2 ms can stop the whole site for as long as that slow query runs. So tell Postgres to give up quickly, and try again if it does.

```sql
SET lock_timeout = '2s';
ALTER TABLE orders ADD COLUMN notes text NOT NULL DEFAULT '';
```

Adding a column like this is quick, even with a default. It took 2 ms on a million rows, because Postgres stores the default once and doesn't touch the rows. (Before version 11 it rewrote the whole table, and a lot of advice online is still about that.) If the default is different for each row, such as `gen_random_uuid()`, it does have to rewrite the table, and that took 2.3 seconds with everyone locked out. The time grows with the table, so 100 million rows would take minutes.

A normal `CREATE INDEX` lets people read but not write until it is done. Use this instead.

```sql
CREATE INDEX CONCURRENTLY orders_status_idx ON orders (status);
```

It goes through the table twice and takes longer, but nobody has to wait. It can't run inside a transaction. If it fails, it leaves a broken index behind that you have to drop.

Making a column `NOT NULL` has to check every row, and nobody can use the table during that. You can do the check first, with a weaker lock that lets everyone keep working.

```sql
ALTER TABLE orders ADD CONSTRAINT notes_not_null
    CHECK (notes IS NOT NULL) NOT VALID;
ALTER TABLE orders VALIDATE CONSTRAINT notes_not_null;
ALTER TABLE orders ALTER COLUMN notes SET NOT NULL;
ALTER TABLE orders DROP CONSTRAINT notes_not_null;
```

`NOT VALID` means that only new rows are checked. `VALIDATE` then goes through the old ones. After that, Postgres knows there are no `NULL`s, and `SET NOT NULL` is instant.

Some changes, like renaming a column or changing its type, have no safe version, because the old and the new code run side by side for a while during a deployment. Do those in steps.

1. Add the new column.
2. Deploy code that writes to both columns.
3. Copy the old values over, a few thousand rows at a time, so that no transaction holds its locks for long.
4. Deploy code that reads from the new column but still writes to both.
5. Deploy code that no longer uses the old column at all.
6. Drop the old column once no server is running the earlier code.

At every step, the code that is running works with the table as it is.

## Partitions

A partitioned table looks like one table but is stored as several. You choose how to split it, usually by time.

```sql
CREATE TABLE events (
    id         bigint GENERATED ALWAYS AS IDENTITY,
    created_at timestamptz NOT NULL,
    PRIMARY KEY (id, created_at)
) PARTITION BY RANGE (created_at);

CREATE TABLE events_2025_q1 PARTITION OF events
    FOR VALUES FROM ('2025-01-01') TO ('2025-04-01');
```

The best reason to do this is deleting old data. With our orders of 2025 split like this, one quarter has about 260,000 rows. Dropping it took 1 ms, because Postgres just removes the file. Deleting the same number of rows with `DELETE` took 240 ms, and it leaves all of them behind as dead rows for vacuum.

It also helps queries that filter by time. A query for April only opens the second quarter. But a query for one user has to look in all four, so for that you are worse off than before. The column you split by also has to be part of the primary key. It can wait until deleting old rows or vacuuming the table has become a problem.

## Replicas

A replica is a second server with a copy of the data. The main server, called the primary, sends it the write-ahead log, and the replica applies the same changes. You can send reads to it, but not writes.

The copy is always a little behind, and that leads to one typical bug. A user changes their name, which goes to the primary. The page reloads and reads from the replica, which hasn't received the change yet, so the old name is still there. The usual fix is to read from the primary for a few seconds after a user has changed something. Reports and search can go to the replica, since nobody notices if they are a second old.

This query on the primary shows how far behind each replica is.

```sql
SELECT client_addr, replay_lag FROM pg_stat_replication;
```

## What to check when it is slow

Start with what is running right now. This lists transactions that have been open for more than a minute, and those are behind many of the problems above.

```sql
SELECT pid, state, now() - xact_start AS open_for, query
FROM pg_stat_activity
WHERE xact_start < now() - interval '1 minute'
ORDER BY xact_start;
```

Then look at which queries take the most time in total. This needs the `pg_stat_statements` extension, which most hosted databases have.

```sql
SELECT calls,
       round(mean_exec_time)  AS average_ms,
       round(total_exec_time) AS total_ms,
       query
FROM pg_stat_statements
ORDER BY total_exec_time DESC
LIMIT 10;
```

Sort by the total and not the average. A report that takes 5 seconds once a day costs 5 seconds. A query that takes 2 ms and runs a million times a day costs over half an hour.

Dead rows and the last vacuum are here.

```sql
SELECT relname, n_live_tup, n_dead_tup, last_autovacuum
FROM pg_stat_user_tables
ORDER BY n_dead_tup DESC;
```

And this finds indexes that are never used. They still slow down every write.

```sql
SELECT relname, indexrelname,
       pg_size_pretty(pg_relation_size(indexrelid)) AS size
FROM pg_stat_user_indexes
JOIN pg_index USING (indexrelid)
WHERE idx_scan = 0 AND NOT indisunique
ORDER BY pg_relation_size(indexrelid) DESC;
```

If you have replicas, check there too before you drop one. Each server only counts its own queries.
