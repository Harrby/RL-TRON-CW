#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
root=$PWD
agent_dir="$root/src/tron/python"

usage() {
    cat <<'EOF'
Usage:
  ./rl settings [PROFILE]
  ./rl watch CHECKPOINT
  ./rl play CHECKPOINT
  ./rl train PROFILE CHECKPOINT
  ./rl experiment PROFILE CHECKPOINT EXPERIMENT_ID RUN_ID
  ./rl eval CHECKPOINT
  ./rl game {normal|START-NORMAL|main|block|escape|mixed|proactive}

play starts a graphical game and its Python agent.
For headless runs, start train, experiment or eval, then game in another terminal.
EOF
}

fail() {
    echo "$*" >&2
    exit 1
}

select_checkpoint() {
    local name=$1
    [[ "$name" == *.pt && "$name" != */* ]] ||
        fail "Use a .pt filename from src/tron/python/checkpoints/"
    export TRON_CHECKPOINT="$name"
}

require_checkpoint() {
    [[ -f "$agent_dir/checkpoints/$TRON_CHECKPOINT" ]] ||
        fail "Checkpoint does not exist: $TRON_CHECKPOINT"
}

run_game() {
    local build=$1
    local preset=$2
    shift 2

    local binary="$root/build/$build/src/armagetronad_main"
    local config_dir="$root/config/rl/$preset"

    [[ -x "$binary" ]] || fail "Missing game executable: $binary"
    [[ -f "$config_dir/autoexec.cfg" ]] || fail "Missing preset: $preset"

    echo "[GAME] build=$build preset=$preset"
    exec "$binary" "$@" \
        --datadir "$root" \
        --userdatadir "$root/build/$build" \
        --userconfigdir "$config_dir" \
        --resourcedir "$root/build/$build/resource/included"
}

case "${1:-help}" in
    settings)
        [[ $# -le 2 ]] || fail "Usage: ./rl settings [PROFILE]"
        export TRON_PROFILE="${2:-standard}"
        exec "$agent_dir/.venv/bin/python" "$agent_dir/training_config.py"
        ;;
    watch)
        [[ $# == 2 ]] || fail "Usage: ./rl watch CHECKPOINT"
        select_checkpoint "$2"
        require_checkpoint
        export TRON_MODE=eval TRON_PROFILE=standard
        echo "[WATCH] checkpoint=$TRON_CHECKPOINT"
        run_game native watch
        ;;
    play)
        [[ $# == 2 ]] || fail "Usage: ./rl play CHECKPOINT"
        select_checkpoint "$2"
        require_checkpoint
        export TRON_MODE=eval TRON_PROFILE=standard
        echo "[PLAY] checkpoint=$TRON_CHECKPOINT"
        run_game native play
        ;;

    train)
        [[ $# == 3 ]] || fail "Usage: ./rl train PROFILE CHECKPOINT"
        select_checkpoint "$3"
        # training_config.py validates the profile against PROFILES.
        if [[ "$2" == block_escape ]]; then require_checkpoint; fi
        export TRON_MODE=train TRON_PROFILE="$2"
        exec "$agent_dir/.venv/bin/python" "$agent_dir/rl_agent.py"
        ;;

    experiment)
        [[ $# == 5 ]] || fail "Usage: ./rl experiment PROFILE CHECKPOINT EXPERIMENT_ID RUN_ID"
        select_checkpoint "$3"
        # training_config.py validates the profile against PROFILES.
        if [[ "$2" == block_escape ]]; then require_checkpoint; fi
        export TRON_MODE=train TRON_PROFILE="$2"
        export TRON_EXPERIMENT=1 TRON_EXPERIMENT_ID="$4" TRON_RUN_ID="$5"
        exec "$agent_dir/.venv/bin/python" "$agent_dir/rl_agent.py"
        ;;

    eval)
        [[ $# == 2 ]] || fail "Usage: ./rl eval CHECKPOINT"
        select_checkpoint "$2"
        require_checkpoint
        export TRON_MODE=eval TRON_PROFILE=standard
        exec "$agent_dir/.venv/bin/python" "$agent_dir/rl_agent.py"
        ;;

    game)
        [[ $# == 2 ]] || fail "Usage: ./rl game SCENARIO"
        case "$2" in
            proactive) run_game test_server_g++ normal --headless-rl ;;
            normal|START-NORMAL|main|block|escape|mixed)
                run_game test_server_g++ "$2" --headless-rl
                ;;
            *) fail "Unknown game scenario: $2" ;;
        esac
        ;;

    help|-h|--help) usage ;;
    *) usage >&2; exit 2 ;;
esac
