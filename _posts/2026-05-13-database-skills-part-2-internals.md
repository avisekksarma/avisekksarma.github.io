---
layout: post
title: "Databases Part 2, Internals"
date: 2026-05-13
categories: [Tech, databases, backend, series]
tags: [databases, backend, systems, sql]
series: "Databases"
series_part: 2
description: "What an index does, how to read a query plan, and how round trips, connections and locks slow an application down."
---

[Part 1](/blog/2026/database-skills-part-1-foundations/) designed a small shop with users, orders and order items. This post is about what happens when the tables get big and many people use them at once.

To have something to measure, fill the tables with 100,000 users and a million orders. This gives each user 10 orders, and one order in 50 is still pending.

```sql
INSERT INTO users (email, full_name)
SELECT 'user' || n || '@example.com', 'User ' || n
FROM generate_series(1, 100000) AS n;

INSERT INTO orders (user_id, status, created_at)
SELECT 1 + (n * 7919::bigint) % 100000,
       CASE WHEN n % 50 = 0 THEN 'pending' ELSE 'shipped' END,
       timestamptz '2025-01-01' + n * interval '30 seconds'
FROM generate_series(1, 1000000) AS n;

VACUUM ANALYZE;
```

The timings below are from Postgres 18 on a laptop with an M4 chip, where everything fits in memory. Yours will be different, but the ratios should look similar.

## Indexes

Let's find the orders of one user.

```sql
SELECT * FROM orders WHERE user_id = 42;
```

Without an index, Postgres has no idea where those 10 rows are, so it reads the whole table. It stores tables in pages of 8 KB, and this one has 7,353 of them. The query takes 24 ms and throws away 999,990 rows.

```sql
CREATE INDEX orders_user_id_idx ON orders (user_id);
```

Now it takes 0.02 ms, over a thousand times less, and reads 13 pages.

An index is a second, sorted copy of the column, where each entry says where its row is. It is stored as a tree called a B-tree. The page at the top says which page to look at next for a given value, that one points to a page further down, and the lowest level has the entries themselves.

<figure class="fig" markdown="0">{% include figures/btree-lookup.svg %}</figure>

One page holds hundreds of entries, so the tree stays flat. Ours has three levels for a million rows. That explains the 13 pages, 3 in the index and then 10 in the table, because the user's 10 orders are on 10 different pages.

Postgres creates an index for primary keys and `UNIQUE` columns by itself. It [doesn't do that for foreign keys](https://www.postgresql.org/docs/current/ddl-constraints.html). `orders.user_id` had no index until we made one, and this is easy to forget.

## When an index doesn't help

Say we put an index on `status`. Looking for pending orders uses it, since they are 2% of the table. Looking for shipped orders doesn't. They are the other 98%, and it is quicker to read the table from start to end than to jump to almost every page through an index.

If you only ever search for the rare value, index only those rows.

```sql
CREATE INDEX orders_pending_idx ON orders (created_at)
WHERE status = 'pending';
```

This is a partial index. It takes 456 KB, while a full index on `status` takes 6.8 MB.

An index can have several columns, and their order matters. It is sorted by the first column, and by the second one where the first is equal, like a phone book sorted by last name and then first name. An index on `(user_id, status)` is good for finding a user's orders, or a user's pending orders. It is of little use for finding all pending orders, just like a phone book when you only know the first name. (Since version 18 Postgres can sometimes skip through such an index, but only when the first column has few different values.)

Indexes also make writing slower, because every new row has to go into each of them. Inserting 200,000 rows into a small test table took about 0.35 seconds with only a primary key, and 1.4 seconds with five more indexes. So add an index when you have a query that needs it.

## Asking Postgres what it did

Put `EXPLAIN ANALYZE` in front of a query, and Postgres runs it and shows you how. This is the first query again, before the index was there. (Postgres prints the first three lines as one.)

```
Seq Scan on orders
    (cost=0.00..19853.00 rows=10 width=32)
    (actual time=0.490..23.804 rows=10.00 loops=1)
  Filter: (user_id = 42)
  Rows Removed by Filter: 999990
  Buffers: shared hit=7353
Execution Time: 23.812 ms
```

`Seq Scan` means it read the whole table. The first brackets are what Postgres expected, and the second are what happened. The cost is in made up units that are only good for comparing plans, so look at the actual time, which is in milliseconds. `Buffers` is the number of pages.

A bigger plan has several of these steps, indented under each other. The innermost ones run first. There are three things to check.

1. Is there a `Seq Scan` that removes nearly all the rows it reads? That query probably needs an index.
2. Are the expected and the actual number of rows far apart, like 100 and 80,000? Postgres picks its plan from the estimate, so a wrong one leads to a bad plan. Running `ANALYZE orders` updates the statistics it uses.
3. Is `loops` large? The time shown is for one loop, so a step that takes 0.05 ms and runs 100,000 times takes 5 seconds.

`EXPLAIN ANALYZE` really runs the query. With an `UPDATE` or a `DELETE` it changes your data, so wrap it in a transaction and roll back.

## Too many small queries

Sometimes every query is fast and the page is still slow. This is the usual reason.

```python
orders = session.query(Order).limit(500).all()
for order in orders:
    print(order.user.email)
```

It looks like one query. But `order.user` isn't loaded yet, so each time around the loop the ORM asks the database for one user. That makes 501 queries, 1 for the orders and 500 for the users. It is called the N+1 problem.

With the program and the database on the same laptop, the 501 queries took 24 ms, and a single join took 1 ms. On a real server it is worse, because the database is usually on another machine. If a round trip over the network takes 1 ms, 501 of them are half a second of waiting, no matter how fast the queries are.

The fix is to tell the ORM up front what you need.

```python
orders = (
    session.query(Order)
    .options(joinedload(Order.user))
    .limit(500)
    .all()
)
```

To find these, log the queries of one request and look for the same query repeated with different ids.

## Connections

Postgres starts a separate process for every connection. Opening one took 0.8 ms on the test database, while a lookup by id took 0.07 ms, so connecting cost about ten times as much as the query. That is without encryption or a network, which both add to it. There is also a limit, 100 connections by default.

So applications keep a few connections open and share them, which is called a connection pool. A request borrows one, runs its queries and gives it back. If all of them are taken, it waits.

A small pool can serve many requests, because each one only needs a connection for a moment. If a request holds it for 5 ms, one connection can serve 200 requests per second (1000 / 5), and 10 connections can serve 2,000. That is also why you shouldn't call a slow external API in the middle of a transaction. The connection does nothing while it waits, and nobody else can use it.

Every copy of your application has its own pool. With 10 copies and 20 connections each you need 200, and the default limit is 100. At that point people put PgBouncer in front of Postgres, a small program that shares a few real connections among all of them.

## Locks

When a transaction updates a row, it locks that row until it commits or rolls back. Someone else who wants to update the same row has to wait. Reading doesn't wait, since readers get the old version of the row. ([The post on ACID](/blog/2026/acid-properties-demystified/) covers what each transaction gets to see.)

Two transactions can end up waiting for each other. Say A moves money from account 1 to account 2, and B moves money from 2 to 1 at the same time. Each updates the account it takes money from first.

<figure class="fig" markdown="0">{% include figures/deadlock.svg %}</figure>

A has locked row 1 and needs row 2. B has locked row 2 and needs row 1. Neither can continue, and that is a deadlock. Postgres checks for this when something has been waiting for one second. It then cancels one of the two with `ERROR: deadlock detected`, and the other one goes on.

The way to avoid it is to always lock rows in the same order. If both transfers lock the lower id first, the second one waits at the start, before it holds anything the first one needs.

```sql
BEGIN;
SELECT id FROM accounts WHERE id IN (1, 2) ORDER BY id FOR UPDATE;
UPDATE accounts SET balance = balance - 100 WHERE id = 2;
UPDATE accounts SET balance = balance + 100 WHERE id = 1;
COMMIT;
```

If everything suddenly hangs, this query shows who is waiting and who is in the way.

```sql
SELECT blocked.pid,
       blocked.query   AS waiting,
       blocking.pid    AS blocked_by,
       blocking.state,
       blocking.query  AS last_query
FROM pg_stat_activity AS blocked
JOIN pg_stat_activity AS blocking
  ON blocking.pid = ANY (pg_blocking_pids(blocked.pid));
```

Look for a blocker whose state is `idle in transaction`. That is a connection that ran `BEGIN`, took a lock and then went quiet, often because the code crashed or is waiting for something else. You can end it with `SELECT pg_terminate_backend(pid)`, which rolls back its work.

[Part 3](/blog/2026/database-skills-part-3-production/) is about changing and looking after a database like this while it is in use.
