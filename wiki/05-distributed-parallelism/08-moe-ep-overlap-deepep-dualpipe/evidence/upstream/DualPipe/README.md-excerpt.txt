# Source: .cache/upstream/DualPipe/README.md (lines 1-40)

1: # DualPipe
2: 
3: DualPipe is an innovative bidirectional pipeline parallelism algorithm introduced in the [DeepSeek-V3 Technical Report](https://arxiv.org/pdf/2412.19437). It achieves full overlap of forward and backward computation-communication phases, also reducing pipeline bubbles. For detailed information on computation-communication overlap, please refer to the [profile data](https://github.com/deepseek-ai/profile-data).
4: 
5: ### Schedules
6: 
7: ![dualpipe](images/dualpipe.png)
8: 
9: Example DualPipe scheduling for 8 PP ranks and 20 micro-batches in two directions.
10: The micro-batches in the reverse direction are symmetric to those in the forward direction, so
11: we omit their batch ID for illustration simplicity. Two cells enclosed by a shared black border
12: have mutually overlapped computation and communication
13: 
14: ## DualPipeV
15: 
16: DualPipeV is a concise V-shape schedule derived from DualPipe using a "cut-in-half" procedure, introduced by Sea AI Lab as "Cut-in-half" in their [blog post](https://hackmd.io/@ufotalent/r1lVXsa9Jg). Thanks to them for this efficient schedule!
17: 
18: ### Schedules
19: 
20: ![dualpipev](images/dualpipev.png)
21: 
22: Example DualPipeV scheduling for 4 PP ranks (8 PP stages) and 10 micro-batches.
23: 
24: ## Pipeline Bubbles and Memory Usage Comparison (based on the same number of PP stages)
25: 
26: | Method      | Bubble                          | Parameter Per Device | Activation Per Device | #Devices |
27: |-------------|---------------------------------|----------------------|-----------------------|----------|
28: | 1F1B        | (*PP*-1)(𝐹+𝐵)                   | 1×                   | *PP*                  | *PP*     |
29: | ZB1P        | (*PP*-1)(𝐹+𝐵-2𝑊)               | 1×                   | *PP*                  | *PP*     |
30: | DualPipe    | (*PP*/2-1)(𝐹&𝐵+𝐵-3𝑊)           | 2×                   | *PP*+1                | *PP*     |
31: | DualPipeV   | (*PP*/2-1)(𝐹&𝐵+𝐵-3𝑊)           | 2×                   | *PP*+1                | *PP*/2   |
32: 
33: *PP* denotes the number of pp stages (even).
34: 𝐹 denotes the execution time of a forward chunk, 𝐵 denotes the execution time of a
35: full backward chunk, 𝑊 denotes the execution time of a "backward for weights" chunk, and 𝐹&𝐵
36: denotes the execution time of two mutually overlapped forward and backward chunks.
37: 
38: ## Quick Start
39: 
40: The usage is shown in the following example:
