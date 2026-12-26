---
layout: post
title: "ACID and Isolation Levels"
date: 2026-05-01
categories: [Tech, databases, backend]
tags: [databases, backend, systems, sql]
description: "What the four ACID guarantees promise, the bugs that isolation levels allow, and how to choose a level."
---

ACID is four promises that a database makes about transactions. Atomicity, consistency and durability mostly work without you thinking about them. Isolation is different. Its default setting in Postgres allows some bugs that only show up when two users do something at the same moment, so most of this post is about that.

The examples are for Postgres, and the behaviour described here is that of version 18.

## Atomicity

A transaction either happens completely or not at all. The usual example is moving money.

```sql
BEGIN;
UPDATE accounts SET balance = balance - 100 WHERE id = 1;
UPDATE accounts SET balance = balance + 100 WHERE id = 2;
COMMIT;
```

If the server crashes between the two updates, the first one is gone after the restart, and account 1 still has its 100.

Postgres doesn't have to undo anything for this. An update never overwrites the old row. It writes a new version of the row next to the old one, marked with the number of the transaction that wrote it. Readers skip versions whose transaction never committed. [Part 3 of the database posts](/blog/2026/database-skills-part-3-production/) shows what those versions look like.

## Consistency

The database checks the rules you have declared and rejects a change that breaks one of them.

```sql
CREATE TABLE accounts (
    id      integer PRIMARY KEY,
    balance integer NOT NULL CHECK (balance >= 0)
);
```

With this table, a transfer that would take an account below zero fails, and the whole transaction is rolled back. If you leave out the `CHECK`, Postgres will store a negative balance without complaint. It only knows the rules you wrote down.

## Durability

Once `COMMIT` returns, the change survives a crash. Before it returns, Postgres writes the change to a file called the write-ahead log (WAL) and makes sure it has reached the disk. The table itself is updated on disk later. If the server crashes in between, Postgres reads the log at startup and applies whatever is missing.

The log makes this cheap. A transaction may touch rows all over the disk, but the log is one file that is only written at the end.

You can trade some of this for speed.

```sql
SET LOCAL synchronous_commit = off;
```

Now `COMMIT` in this transaction doesn't wait for the disk. A background process writes the log every 200 ms by default, and [the documentation](https://www.postgresql.org/docs/current/wal-async-commit.html) says a commit can be at risk for up to three times that. So a crash can lose about the last 600 ms of commits. That is fine for page views and not for payments.

## Isolation

Transactions run at the same time, and isolation decides how much of each other's work they see. The default level in Postgres is Read Committed. Each statement sees everything that was committed before that statement started. This allows four kinds of surprises.

First, a row can change while you are working. You read a balance and get 1000. Someone else sets it to 500 and commits. You read it again in the same transaction and get 500. This is called a non-repeatable read.

Second, rows can appear. You count the active users and get 10. Someone adds one. You count again and get 11. This is a phantom read.

Third, an update can get lost. Two requests both read a balance of 1000. The first one subtracts 100 in its own code and writes 900. The second one subtracts 200 from the 1000 it read and writes 800. The final balance is 800, but it should be 700. The first withdrawal has disappeared.

Fourth, two correct decisions can add up to a wrong one. A hospital needs at least one doctor on call, and right now Alice and Bob both are. Both want to go home. Each transaction counts the doctors on call, sees two, and takes its own doctor off.

<figure class="fig" markdown="0">{% include figures/write-skew.svg %}</figure>

Both commit, and nobody is on call. Neither transaction did anything wrong on its own. They also changed different rows, so there was no conflict for the database to notice. This is called write skew.

There is a fifth one, the dirty read, where you see changes that haven't been committed yet. Postgres never allows it. You can ask for the lower level Read Uncommitted, but it behaves the same as Read Committed.

## The levels

| Can this happen?    | Read Committed | Repeatable Read | Serializable |
| ------------------- | -------------- | --------------- | ------------ |
| Dirty read          | no             | no              | no           |
| Non-repeatable read | yes            | no              | no           |
| Phantom read        | yes            | no              | no           |
| Lost update         | yes            | no, error       | no, error    |
| Write skew          | yes            | yes             | no, error    |

The SQL standard allows phantom reads at Repeatable Read. Postgres doesn't.

In Repeatable Read, the transaction works on a snapshot of the database. The snapshot is taken at the first query, not at `BEGIN`, and everything committed after that is invisible. This is what you want for a report, where several queries have to agree with each other.

```sql
BEGIN ISOLATION LEVEL REPEATABLE READ;
SELECT count(*) FROM orders WHERE status = 'pending';
SELECT count(*) FROM orders WHERE status = 'shipped';
COMMIT;
```

If you try to update a row that someone else changed after your snapshot, you get an error. That is how it stops lost updates.

Serializable goes further. The result has to be the same as if the transactions had run one after the other. For the doctors there is no such order. Whoever went second would have counted one doctor and stayed. So Postgres lets one of them commit and stops the other.

```
ERROR:  could not serialize access due to read/write
        dependencies among transactions
```

This isn't a bug in your code. The database is asking you to try again, and your code has to do that. On the second try, the transaction counts one doctor and gives the right answer.

```python
from psycopg.errors import SerializationFailure

COUNT = "SELECT count(*) FROM doctors WHERE on_call"
GO_OFF = "UPDATE doctors SET on_call = false WHERE name = %s"

def go_off_call(conn, name):
    for attempt in range(3):
        try:
            with conn.transaction():
                conn.execute("SET TRANSACTION ISOLATION LEVEL "
                             "SERIALIZABLE")
                if conn.execute(COUNT).fetchone()[0] < 2:
                    return False
                conn.execute(GO_OFF, (name,))
            return True
        except SerializationFailure:
            continue
    raise RuntimeError("still failing after 3 tries")
```

## Which one to use

Stay on Read Committed for most things, and look for places where your code reads something, decides, and then writes. Those are where the bugs are. There are three ways to fix them, from the simplest to the heaviest.

First, see if it fits in one statement. `SET balance = balance - 100` can't lose an update, because the second transaction waits for the first and then uses the new balance. Booking a seat works the same way.

```sql
UPDATE seats SET user_id = 7
WHERE id = 12 AND user_id IS NULL;
```

If two people try this at once, one of them updates a row and the other updates zero rows. Your code checks that number and knows who got the seat.

If you have to read first, lock the rows you read. A second transaction that runs this query waits until the first one is finished, and then sees the new state.

```sql
SELECT name FROM doctors WHERE on_call FOR UPDATE;
```

A lock only works on rows that exist. If the rule is about rows that might be added, such as at most five bookings for a time slot, there is nothing to lock yet. That is when Serializable is worth it, together with the retry.
