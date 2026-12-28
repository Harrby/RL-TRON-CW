########## Ablation tests ############
# 0 - Its just default

# 1- Rays only test [disabled scalars, territory]
# TRON_SEED=67 \
# TRON_TRAIN_STEPS=110_000 \
# ./rl experiment standard RAY.pt RAY RAY

# 2- Ray+local_grid [disabled scalars, territory]
# TRON_SEED=67 \
# TRON_TRAIN_STEPS=110_000 \
# ./rl experiment standard RAY_LOCAL.pt RAY_LOCAL RAY_LOCAL

# 3- Ray+local_grid+global_grid [disabled scalars, territory]
# TRON_SEED=67 \
# TRON_TRAIN_STEPS=110_000 \
# ./rl experiment standard RAY_LOCAL_GLOBAL.pt RAY_LOCAL_GLOBAL RAY_LOCAL_GLOBAL

# 4- local_grid+global_grid [disabled scalars, territory]
# TRON_SEED=67 \
# TRON_TRAIN_STEPS=110_000 \ 
# ./rl experiment standard LOCAL_GLOBAL.pt LOCAL_GLOBAL LOCAL_GLOBAL

# 5- Ray+global_grid [disabled scalars, territory]
# TRON_SEED=67 \
# TRON_TRAIN_STEPS=110_000 \
# ./rl experiment standard RAY_GLOBAL.pt RAY_GLOBAL RAY_GLOBAL

# 6- local_grid [disabled scalars, territory]
# TRON_SEED=67 \
# TRON_TRAIN_STEPS=110_000\
# ./rl experiment standard LOCAL.pt LOCAL LOCAL

# 7- global_grid [disabled scalars, territory]
# TRON_SEED=67 \
# TRON_TRAIN_STEPS=110_000\
# ./rl experiment standard GLOBAL.pt GLOBAL GLOBAL
#----------------------------------------------------------------------------
# KEY ONES: Rays Only+scalars (8 done),  Local+global+scalars (11 done), Rays+local+global+scalars (10)
# Then:  Rays +reward shaping,   rays+local+global+scalars+reward shaping


# All experiments w/ reward shaping disabled.
#############
# 8- Rays only test [enabled scalars, territory]
# TRON_SEED=67 \
# TRON_TRAIN_STEPS=110_000 \
# ./rl experiment standard sRAY.pt sRAY sRAY

# 9- Ray+local_grid [enabled scalars, territory]
# TRON_SEED=67 \
# TRON_TRAIN_STEPS=110_000\
# ./rl experiment standard sRAY_LOCAL.pt sRAY_LOCAL sRAY_LOCAL

# 10- Ray+local_grid+global_grid [enabled scalars, territory]
# TRON_SEED=67 \
# TRON_TRAIN_STEPS=110_000\
# ./rl experiment standard sRAY_LOCAL_GLOBAL.pt sRAY_LOCAL_GLOBAL sRAY_LOCAL_GLOBAL

# 11- local_grid+global_grid [enabled scalars, territory]
# TRON_SEED=67 \
# TRON_TRAIN_STEPS=110_000\
# ./rl experiment standard sLOCAL_GLOBAL.pt sLOCAL_GLOBAL sLOCAL_GLOBAL

# 12- Ray+global_grid [enabled scalars, territory]
# TRON_SEED=67 \
# TRON_TRAIN_STEPS=110_000\
# ./rl experiment standard sRAY_GLOBAL.pt sRAY_GLOBAL sRAY_GLOBAL

# 13- local_grid [enabled scalars, territory]
# TRON_SEED=67 \
# TRON_TRAIN_STEPS=110_000\
# ./rl experiment standard sLOCAL.pt sLOCAL sLOCAL

# 14- global_grid [enabled scalars, territory]
# TRON_SEED=67 \
# TRON_TRAIN_STEPS=110_000\
# ./rl experiment standard sGLOBAL.pt sGLOBAL sGLOBAL

#~~~~~~~~~~~~~~~~ Reward shaping ~~~~~~~~~~~~~~
# 10- Ray, local, global, enable scalar, enable reward shaping
# --> need to manually set DISABLE_TARGET_REWARD=False
# TRON_SEED=67 \
# TRON_TRAIN_STEPS=110_000 \
# ./rl experiment standard sRAY_LOCAL_GLOBAL_REWARD.pt sRAY_LOCAL_GLOBAL_REWARD sRAY_LOCAL_GLOBAL_REWARD

# 8- Rays, enable scalar, enable reward shaping
# --> need to manually set DISABLE_TARGET_REWARD=False
# TRON_SEED=67 \
# TRON_TRAIN_STEPS=110_000 \
# ./rl experiment standard sRAY_REWARD.pt sRAY_REWARD sRAY_REWARD

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~



EVAL_MODE = 8
EPSILON_DECAY = 100_000
DISABLE_TARGET_REWARD = False