---
layout: project
title: Quasar, a replicated key value store
description: A key value store built on Raft with linearizable reads, a write ahead log, and snapshots.
summary: A Raft replicated state machine with term-based leader election, log-matching replication, majority-quorum commit, plus crash-durable WAL, snapshot compaction, and InstallSnapshot catch-up under crash and partition. Linearizable reads go through a majority quorum check so an isolated leader cannot return stale state, with an interactive lab on a live three-node cluster.
importance: 1
category: Engineering
year: 2026
tech:
  - Raft
  - SMR
  - WAL
  - FastAPI
  - Python
github: https://github.com/avisekksarma/nebula/tree/main/projects/quasar
---

Quasar is a replicated key value store that runs as a Raft state machine. The nodes elect a leader by term and replicate an ordered log. A write commits only after a majority agrees, and only committed operations reach the KV map.

Each node keeps a write ahead log that survives crashes, and it compacts committed state into snapshots. A follower that falls behind the leader's retained log catches up through InstallSnapshot. The cluster is designed to stay consistent when the leader crashes, a follower restarts, or the network partitions.

For reads, the leader confirms its term with a majority before it answers a `GET`. That way an isolated or former leader can't return stale state.

There is also an interactive lab that runs on the same three node processes. You can step through an election, a partition, a crash, and recovery from a stale leader.

The source is in [projects/quasar](https://github.com/avisekksarma/nebula/tree/main/projects/quasar), part of my [nebula](https://github.com/avisekksarma/nebula) repo.
