########## Ablation tests ############
# 0 - Its just default
# 1- Rays only test [disabled scalars, territory]
# 2- Ray+local_grid [disabled scalars, territory]
# TRON_SEED=67 \
# ./rl experiment standard ray_local_release.pt RAY_LOCAL RAY_LOCAL


# 3- Ray+local_grid+global_grid [disabled scalars, territory]
# TRON_SEED=67 \
# ./rl experiment standard ray_global.pt RAY_LOCAL_GLOBAL RAY_LOCAL_GLOBAL

# 4- local_grid+global_grid [disabled scalars, territory]
# TRON_SEED=67 \
# ./rl experiment standard local_global.pt LOCAL_GLOBAL LOCAL_GLOBAL

# 5- Ray+global_grid [disabled scalars, territory]
# TRON_SEED=67 \
# ./rl experiment standard ray_global.pt RAY_GLOBAL RAY_GLOBAL

# 6- local_grid [disabled scalars, territory]
# TRON_SEED=67 \
# ./rl experiment standard local.pt LOCAL LOCAL

# 7- global_grid [disabled scalars, territory]
# TRON_SEED=67 \
# ./rl experiment standard _global.pt GLOBAL GLOBAL
#----------------------------------------------------------------------------
# 8- Rays only test [enabled scalars, territory]
# TRON_SEED=67 \
# ./rl experiment standard sRAY.pt sRAY sRAY

# 9- Ray+local_grid [enabled scalars, territory]
# TRON_SEED=67 \
# ./rl experiment standard sRAY_LOCAL.pt sRAY_LOCAL sRAY_LOCAL

# 10- Ray+local_grid+global_grid [enabled scalars, territory]
# TRON_SEED=67 \
# ./rl experiment standard sRAY_LOCAL_GLOBAL.pt sRAY_LOCAL_GLOBAL sRAY_LOCAL_GLOBAL

# 11- local_grid+global_grid [enabled scalars, territory]
# TRON_SEED=67 \
# ./rl experiment standard sLOCAL_GLOBAL.pt sLOCAL_GLOBAL sLOCAL_GLOBAL

# 12- Ray+global_grid [enabled scalars, territory]
# TRON_SEED=67 \
# ./rl experiment standard sRAY_GLOBAL.pt sRAY_GLOBAL sRAY_GLOBAL

# 13- local_grid [enabled scalars, territory]
# TRON_SEED=67 \
# ./rl experiment standard sLOCAL.pt sLOCAL sLOCAL

# 14- global_grid [enabled scalars, territory]
# TRON_SEED=67 \
# ./rl experiment standard sGLOBAL.pt sGLOBAL sGLOBAL



EVAL_MODE = 14