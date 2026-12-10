# Auto-research — N+1 in idea/compose space

| Gen | Method | Verdict |
|-----|--------|---------|
| 1 | Discrete next-address CE + compose attn decode | Addr weak; teacher tok strong |
| 2 | Residual next-compose + catalog NN | Wins det_nn; **fails Wiki** |
| 3 | Drawer-restricted softmax + unused probe | Teacher ~0.89; pipe still addr-bound |

Scripts: `experiment_nplus1_loop{1,2,3}.py`  
Results: `RESULTS_NPLUS1_LOOPS.md`
