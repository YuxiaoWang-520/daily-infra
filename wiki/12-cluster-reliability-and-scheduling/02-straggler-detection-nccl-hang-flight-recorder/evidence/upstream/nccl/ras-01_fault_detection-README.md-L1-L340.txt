# Source: docs/examples/08_ras/01_fault_detection/README.md @ 351f33fd087e0c4d0cfb99f1c61dc13da7996c28 (lines 1-340)
     1	<!--
     2	  SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
     3	  SPDX-License-Identifier: Apache-2.0
     4	
     5	  See LICENSE.txt for more license information
     6	-->
     7	
     8	# RAS Fault Detection Example
     9	
    10	This example is an interactive playground for NCCL's **RAS (Reliability,
    11	Availability, Serviceability)** subsystem.  The program itself is
    12	deliberately simple:
    13	
    14	1. It runs a small AllReduce workload — **one operation per second** — so
    15	   the job always has live collective activity for RAS to report on.
    16	2. After `--wait` seconds (default **60**) it injects a configurable fault
    17	   on one or more ranks.
    18	3. It then simply stays alive for `--observe` seconds (default **120**) and
    19	   terminates.
    20	
    21	Everything interesting happens on **your** side: while the job runs, you
    22	connect to it with the RAS client (`ncclras`, or plain `nc`) from another
    23	terminal and watch the live report change as the fault is detected.
    24	
    25	Three fault kinds are available via `--type`: two fatal ones (`exit`,
    26	`suspend`) that end with the rank declared `DEAD`, and a recoverable one
    27	(`sleep`) where the rank becomes a **straggler** and RAS reports a
    28	`MISMATCH` in per-rank collective launch counts.
    29	
    30	## What you will see
    31	
    32	### `--type exit` / `--type suspend` (fatal fault)
    33	
    34	| Phase | When (fault = t 0) | Report shows |
    35	|-------|--------------------|--------------|
    36	| HEALTHY | before the fault | All ranks `RUNNING`, errors `OK`; workload progressing |
    37	| INCOMPLETE | from ~2s | Status still `RUNNING`, errors `INCOMPLETE`; faulted process named by PID/node/GPU, group size drops |
    38	| DEAD | ~60s (`exit`) / ~80s (`suspend`) | Faulted process declared `DEAD` |
    39	| end | t = `--observe` (120s) | Surviving ranks clean up and exit |
    40	
    41	### `--type sleep` (recoverable straggler)
    42	
    43	| Phase | When (fault = t 0) | Report shows |
    44	|-------|--------------------|--------------|
    45	| HEALTHY | before the fault | All ranks `RUNNING`, errors `OK`; workload progressing |
    46	| MISMATCH | 0 – 40s | Status still `RUNNING`, errors `MISMATCH`; the `MISMATCH` warning names the lagging rank and its launch count |
    47	| RECOVERED | 40s → `--observe` | Straggler caught up; back to `RUNNING` / `OK` |
    48	
    49	## Build
    50	
    51	This example requires MPI — it launches with `mpirun`/`srun` and uses MPI for
    52	rank bootstrap and barriers.  The leaf Makefile sets `MPI=1`, so an MPI
    53	compiler wrapper (`mpicxx`) must be on your `PATH`.
    54	
    55	```shell
    56	cd docs/examples/08_ras/01_fault_detection/c
    57	make NCCL_HOME=<path-to-nccl>
    58	```
    59	
    60	## Run
    61	
    62	```shell
    63	# Default: last rank exits 60s in → INCOMPLETE within seconds, DEAD at ~60s
    64	mpirun -np 4 ./ras_fault_detection
    65	
    66	# Suspend mode (SIGSTOP — exercises the keep-alive timeout path, DEAD at ~80s)
    67	mpirun -np 4 ./ras_fault_detection --type suspend
    68	
    69	# Straggler mode: rank 7 stops launching collectives → MISMATCH, then recovers
    70	mpirun -np 8 ./ras_fault_detection --type sleep --ranks 7
    71	
    72	# Fail multiple specific ranks
    73	mpirun -np 8 ./ras_fault_detection --ranks 2,5
    74	
    75	# Allow extra time (3 min) to log in and attach the RAS client
    76	mpirun -np 4 ./ras_fault_detection --wait 180
    77	
    78	# Keep the faulted job around longer for leisurely exploration
    79	mpirun -np 4 ./ras_fault_detection --observe 300
    80	```
    81	
    82	On startup the program prints something like:
    83	
    84	```
    85	════════════════════════════════════════════════════════════
    86	  NCCL RAS Fault Detection Example
    87	════════════════════════════════════════════════════════════
    88	  Ranks   : 8
    89	  Mode    : exit  (fast — socket close)
    90	  Fault   : rank(s) 7, injected after 60s of healthy activity
    91	  Observe : job stays queryable for 120s after the fault
    92	
    93	  RAS is now listening on  gpu-node042:28028
    94	    echo "verbose status" | nc gpu-node042 28028
    95	    ncclras -h gpu-node042 -p 28028 -v
    96	════════════════════════════════════════════════════════════
    97	```
    98	
    99	## Observing
   100	
   101	RAS is queryable for the whole run — from the submitting shell (SLURM leaves
   102	it free once the job is on the reservation) or from any node.  Find the node
   103	the job landed on with `squeue --me`; the RAS port is `28028` by default:
   104	
   105	```shell
   106	# One-shot verbose report (-h host, -p port)
   107	ncclras -h <hostname> -p 28028 -v
   108	
   109	# The same over a raw socket
   110	echo "verbose status" | nc <hostname> 28028
   111	
   112	# Poll every 5s and watch the progression hands-free
   113	watch -n 5 'echo "verbose status" | nc <hostname> 28028'
   114	
   115	# Live event stream — shows PEER_DEAD the moment it fires
   116	ncclras -h <hostname> -p 28028 -m
   117	
   118	# JSON output for scripted inspection
   119	ncclras -h <hostname> -p 28028 -f json
   120	```
   121	
   122	`ncclras` is the RAS client built alongside NCCL (e.g.
   123	`<nccl-build>/bin/ncclras`).  On the job's own node these commands work as
   124	shown — the hostname resolves to the loopback RAS binds to by default, and
   125	`-h`/`-p` default to `localhost`/`28028` (so a bare `ncclras -v` works too).
   126	To query from another machine, set `NCCL_RAS_ADDR` (see below).
   127	
   128	## Options
   129	
   130	| Option | Default | Description |
   131	|--------|---------|-------------|
   132	| `--type MODE` | `exit` | Fault to inject — `exit`, `suspend`, or `sleep` (described above) |
   133	| `--ranks N[,M,…]` | last rank | Comma-separated ranks to fail; rank 0 is always preserved |
   134	| `--wait S` | `60` | Seconds of healthy AllReduce activity before the fault — your window to connect |
   135	| `--observe S` | `120` | Seconds the job stays alive (and queryable) after the fault |
   136	| `--help` | | Print usage |
   137	
   138	### Environment variables
   139	
   140	| Variable | Default | Effect |
   141	|----------|---------|--------|
   142	| `NCCL_RAS_ADDR` | `localhost:28028` | RAS client bind address (host **and** port) — the runtime way to change the port. Set to `<host-ip>:28028` to allow connections from other hosts (`<host-ip>` = `0.0.0.0` accepts *any* host — mind the security exposure). |
   143	| `NCCL_RAS_ENABLE` | `1` | Master switch for RAS. Set to `0` to disable the subsystem entirely (no daemon, no client socket) — this example has nothing to query in that case. |
   144	
   145	The default port `28028` is a compile-time constant (`NCCL_RAS_CLIENT_PORT`).
   146	
   147	---
   148	
   149	## Annotated output walkthrough
   150	
   151	The blocks below are real `ncclras -v` reports (with identifying details
   152	masked) from an 8-rank job across 2 nodes (`srun -N2 --ntasks-per-node=4`),
   153	failing rank 7 — the last rank, on GPU 3 of the second node.
   154	
   155	Every report opens with a version banner and a **Job summary** (node /
   156	process / GPU inventory), then a **Communicators** table, then the **Errors**
   157	and **Warnings** sections.  Note the per-rank collective *launch* counts are
   158	**not** in the summary table — they appear only in the `MISMATCH` warning
   159	detail (see the straggler walkthrough).
   160	
   161	### Healthy baseline
   162	
   163	All 8 ranks reporting, one communicator, no errors or warnings:
   164	
   165	```
   166	$ ncclras -v
   167	NCCL version 2.30.7 compiled with CUDA 12.8
   168	CUDA runtime version 12080, driver version 13000
   169	
   170	Job summary
   171	===========
   172	
   173	  Nodes    Processes          GPUs  Processes      GPUs
   174	  (total)   per node   per process    (total)   (total)
   175	      2            4             1          8         8
   176	
   177	Communicators... (0.002s)
   178	=============
   179	
   180	Group     Comms      Nodes     Ranks     Ranks     Ranks   Status  Errors
   181	    #  in group   per comm  per node  per comm  in group
   182	    0         1          2         4         8         8  RUNNING      OK
   183	
   184	Errors
   185	======
   186	
   187	
   188	Warnings
   189	========
   190	```
   191	
   192	**What to notice:**
   193	
   194	- **`RUNNING` / `OK`** — every rank is progressing and reachable over the RAS overlay.
   195	- **`Ranks in group 8`** of an 8-rank job — all ranks running as expected.
   196	- The **Errors** and **Warnings** sections are empty.
   197	- Re-run the query as the job proceeds; the picture stays `RUNNING` / `OK`
   198	  while the workload makes progress.
   199	
   200	---
   201	
   202	### `exit` fault — INCOMPLETE
   203	
   204	Rank 7 has called `exit(0)`; its socket closed and RAS can no longer gather
   205	that process's data.  The communicator **Status stays `RUNNING`** — the
   206	surviving ranks are healthy — while the **Errors** column flags `INCOMPLETE`:
   207	
   208	```
   209	Communicators... (0.002s)
   210	=============
   211	
   212	Group     Comms      Nodes     Ranks     Ranks     Ranks   Status  Errors
   213	    #  in group   per comm  per node  per comm  in group
   214	    0         1          2       3-4         8         7  RUNNING  INCOMPLETE
   215	
   216	Errors
   217	======
   218	
   219	INCOMPLETE
   220	  Missing communicator data from 1 job process
   221	  Process 3748990 on node node1 managing GPU 3
   222	
   223	#0-0 (1bdb83b038775869) INCOMPLETE
   224	  Missing communicator data from 1 rank
   225	  Rank 7 -- GPU 3 managed by process 3748990 on node node1
   226	
   227	Warnings
   228	========
   229	```
   230	
   231	**What to notice:**
   232	
   233	- **`INCOMPLETE`** in the Errors column — RAS is missing data from one
   234	  process.  Only 7 ranks report in (`Ranks in group 7`), and one node now has
   235	  3 ranks (`Ranks per node 3-4`).
   236	- The Errors section names the missing process precisely — PID, node, GPU —
   237	  both at the job level and per communicator (rank 7).
   238	- The status is still `RUNNING`: RAS has not yet declared the peer dead.  It
   239	  keeps retrying for 60s before a verdict, so re-querying during this window
   240	  shows no change.
   241	
   242	---
   243	
   244	### `exit` fault — DEAD
   245	
   246	60s after the socket broke, RAS declares the peer dead.  By this point the
   247	surviving ranks have finished the run and torn down the communicator, so no
   248	live communicator data remains to report — but the dead-peer verdict stands:
   249	
   250	```
   251	Communicators... (0.002s)
   252	=============
   253	
   254	No communicator data collected!
   255	
   256	Errors
   257	======
   258	
   259	DEAD
   260	  1 job process is considered dead (unreachable via the RAS network)
   261	  Process 3748990 on node node1 managing GPU 3
   262	
   263	Warnings
   264	========
   265	```
   266	
   267	**What to notice:**
   268	
   269	- **`DEAD`** — definitive and irreversible; RAS will not reconnect to this
   270	  peer, and the dead process stays identified by PID / node / GPU.
   271	- **`No communicator data collected!`** — there is no live communicator left
   272	  to report here because the surviving ranks have already exited.  Earlier in
   273	  the window (while they were still running) the table showed the reduced
   274	  group, as in the INCOMPLETE report above.
   275	
   276	---
   277	
   278	## Straggler walkthrough (`--type sleep`)
   279	
   280	In sleep mode nothing dies.  The faulted rank simply stops launching
   281	collectives for a while, while the surviving ranks keep launching — without
   282	waiting for completion.  NCCL launches are asynchronous, so the survivors'
   283	per-rank launch counters (which RAS samples live) keep advancing while the
   284	straggler's stays put.  Its RAS thread keeps answering keepalives, so the job
   285	never becomes `INCOMPLETE` and no timeout is involved — the divergence shows
   286	up in the very next query.
   287	
   288	### While the straggler is behind
   289	
   290	Status is still `RUNNING`; the Errors column flags `MISMATCH`, and the detail
   291	lands under **Warnings**:
   292	
   293	```
   294	Group     Comms      Nodes     Ranks     Ranks     Ranks   Status  Errors
   295	    #  in group   per comm  per node  per comm  in group
   296	    0         1          2         4         8         8  RUNNING  MISMATCH
   297	
   298	Errors
   299	======
   300	
   301	
   302	Warnings
   303	========
   304	
   305	#0-0 (78db921d1c117b4a) MISMATCH
   306	  Communicator ranks have different AllReduce operation counts
   307	  7 ranks have launched up to operation 64
   308	  Rank 7 has launched up to operation 60 -- GPU 3 managed by process 1650386 on node node1
   309	```
   310	
   311	**What to notice:**
   312	
   313	- **Status is still `RUNNING`** — the straggler's process is alive and
   314	  reachable.  That is what distinguishes a straggler from the `INCOMPLETE`
   315	  state of a crashed or frozen process.
   316	- **`MISMATCH`** — RAS pinpoints exactly which rank is behind and by how much
   317	  (7 ranks at operation 64, rank 7 at 60), with its PID, node, and GPU.
   318	  Re-query and the gap grows while the straggler sleeps.
   319	- These are **launch** counts sampled host-side, so a rank late to *call*
   320	  `ncclAllReduce` shows up immediately — long before any timeout.  Often the
   321	  first visible sign of a straggler in a real job.
   322	- The detail is a **Warning**, not an Error: a mismatch caught between two
   323	  snapshots can be transient (ranks are never perfectly in lockstep); a
   324	  *persistent* one marks a genuine straggler.
   325	
   326	### After the straggler catches up
   327	
   328	Once the straggler resumes and the queued collectives drain, the launch
   329	counts re-converge and the report returns to the healthy `RUNNING` / `OK`
   330	state shown in the baseline above — with no trace of the earlier divergence.
   331	Unlike `DEAD`, a `MISMATCH` is fully recoverable.
   332	
   333	---
   334	
   335	## Timing
   336	
   337	The fault modes exercise different RAS detection paths.  In every timeline
   338	below `t=0` is the moment of fault injection — `--wait` seconds (default
   339	60) after the workload starts.
   340	
