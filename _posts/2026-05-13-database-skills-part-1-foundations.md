---
layout: post
title: "Databases Part 1, Foundations"
date: 2026-05-13
categories: [Tech, databases, backend, series]
tags: [databases, backend, sql]
series: "Databases"
series_part: 1
description: "Designing a small Postgres schema, and the joins, NULLs and window functions that are easy to get wrong."
---

This is the first of three posts on using a relational database well. It covers designing tables and querying them. [Part 2](/blog/2026/database-skills-part-2-internals/) is about speed and locks, and [Part 3](/blog/2026/database-skills-part-3-production/) is about running a large database while people are using it. Everything is in Postgres, and all three posts use the same small shop as the example.

## The tables

A shop has users. Users place orders, and an order has items.

<figure class="fig" markdown="0">{% include figures/db-schema.svg %}</figure>

There are no pointers between tables. An order belongs to a user because it stores that user's `id`.

```sql
CREATE TABLE users (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    email      text        NOT NULL UNIQUE,
    full_name  text        NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE orders (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id    bigint      NOT NULL REFERENCES users (id),
    status     text        NOT NULL DEFAULT 'pending'
               CHECK (status IN ('pending', 'paid', 'shipped', 'cancelled')),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE order_items (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    order_id     bigint  NOT NULL REFERENCES orders (id),
    product_name text    NOT NULL,
    quantity     integer NOT NULL CHECK (quantity > 0),
    price_cents  integer NOT NULL CHECK (price_cents >= 0)
);
```

Most of the work is in the details.

## Choosing types

Money is stored in cents, as an integer. A `float` can't represent most decimal fractions exactly, and in Postgres `0.1 + 0.2` as floats gives `0.30000000000000004`. Add up enough prices like that and the total is off. If you need fractions of a cent, `numeric` is exact.

Times are `timestamptz`. It stores a moment in time and shows it in whatever time zone you ask for. Plain `timestamp` stores what a clock on the wall said without saying which wall, so "09:00" from a server in Kathmandu and "09:00" from one in Frankfurt look the same.

The ids are `bigint`. A normal `integer` stops at about 2.1 billion, because it has 32 bits and one of them is for the sign. Changing the type later on a big table is a lot of work.

For strings, use `text`. In Postgres it is as fast as `varchar(255)`, and [the documentation](https://www.postgresql.org/docs/current/datatype-character.html) says so. Use a length limit when there is a real rule behind it.

## Letting the database check

Every rule in the table is one that a bug in your code can't break. An order for user 999 is rejected if there is no such user, and so is an order with the status `shiped`.

The foreign key also works in the other direction. Deleting a user who has orders fails. You can write `ON DELETE CASCADE` to delete the orders along with the user, but then one careless `DELETE` can remove much more than you meant. The default is safer.

Make every column `NOT NULL` unless a missing value means something. A `shipped_at` that is empty because the order hasn't shipped is a good use of `NULL`.

## Storing each fact once

If a user's email were copied into every order, changing it would mean updating all of them, and missing one would leave two different answers in the database. So the email is in `users`, and orders point to it. This is what normalization is about, and most of its formal rules follow from storing every fact in one place.

The `orders` table has no column for the total for the same reason. The total is the sum of the items, and a stored copy could be wrong. If adding it up ever gets too slow you can store it, but then you have to keep the two in step.

`price_cents` in `order_items` looks like it breaks the rule, since a shop would also have a price in its product table. But they are two different facts. One is what the product costs today, and the other is what this customer paid.

## Joins

A join puts rows from two tables together where a condition is true. An inner join keeps only the rows that have a match. A left join keeps every row from the first table and fills in `NULL` where nothing matched.

```sql
SELECT u.email, count(o.id) AS orders
FROM users AS u
LEFT JOIN orders AS o ON o.user_id = u.id
GROUP BY u.id;
```

This lists users without any orders too, with a count of 0. It has to be `count(o.id)`, which skips `NULL`. With `count(*)`, a user without orders gets 1, because the left join still produces one row for them.

A condition on the second table can quietly undo a left join. If you add `WHERE o.status = 'pending'`, the users without orders vanish, because their status is `NULL` and `NULL` is never equal to anything. Put the condition in the `ON` part instead, and they stay.

## Counting the same thing twice

This mistake is hard to notice, because the query runs and the answer looks reasonable. Say Alice has two orders.

| Order | Items                                    | Total |
| ----- | ---------------------------------------- | ----- |
| 1     | book for 10, two pens for 2, lamp for 30 | 44    |
| 2     | desk for 100                             | 100   |

Her average order is (44 + 100) / 2 = 72. But if you join the orders with their items, order 1 appears three times, once for each item, and order 2 once. An average over those rows is (44 + 44 + 44 + 100) / 4 = 58. A `count(o.id)` says she has 4 orders.

The fix is to add up the items first, so that there is one row per order, and only then join.

```sql
WITH order_totals AS (
    SELECT o.id, o.user_id, sum(i.price_cents * i.quantity) AS total_cents
    FROM orders AS o
    JOIN order_items AS i ON i.order_id = o.id
    GROUP BY o.id
)
SELECT u.email,
       count(t.id)               AS orders,
       round(avg(t.total_cents)) AS average_cents
FROM users AS u
LEFT JOIN order_totals AS t ON t.user_id = u.id
GROUP BY u.id;
```

Before you add something up after a join, ask how many times each row can appear in the result.

## NULL

`NULL` means that the value isn't known. Comparing anything with an unknown value gives an unknown answer, even `NULL = NULL`. A `WHERE` only keeps rows where the condition is true, so `WHERE full_name = NULL` never finds anything. Write `IS NULL`.

The worst case is `NOT IN`. This query returns no rows if even one order has no user.

```sql
SELECT * FROM users WHERE id NOT IN (SELECT user_id FROM orders);
```

For Postgres, the `NULL` in the list might be any user, so it can't be sure that anyone is missing from it. Our `user_id` is `NOT NULL`, so we are safe here. `NOT EXISTS` doesn't have the problem at all.

## Window functions

`GROUP BY` turns many rows into one. A window function calculates over a group of rows too, but keeps every row. The most common use is getting the latest row for each group.

```sql
SELECT *
FROM (
    SELECT o.*,
           row_number() OVER (
               PARTITION BY user_id ORDER BY created_at DESC
           ) AS n
    FROM orders AS o
) AS numbered
WHERE n = 1;
```

`PARTITION BY` makes a group for each user, and `ORDER BY` sorts inside it. The newest order of each user gets number 1, and the outer query keeps those.

If two rows are tied, `row_number` still gives them different numbers. `rank` gives both the same number and then skips one, so you get 1, 2, 2, 4. `dense_rank` doesn't skip and gives 1, 2, 2, 3.

The same idea works with other functions. `sum(...) OVER (ORDER BY created_at)` is a running total, and `lag(...)` gives you the value from the previous row, which is handy for comparing one month with the last.

[Part 2](/blog/2026/database-skills-part-2-internals/) fills these tables with a million orders and looks at what makes a query slow.
