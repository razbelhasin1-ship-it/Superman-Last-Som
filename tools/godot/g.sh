#!/usr/bin/env bash
# Developer helper.  g.sh import | test <name>|all | run <args...> | shot <script-args...>
# Uses software Vulkan under Xvfb when no display is available.
set -u
cd "$(dirname "$0")/../.."
G="${GODOT:-godot}"
quiet() { grep -vE 'ALSA|alsa|audio_driver|All audio drivers|servers/audio|^\s*$|init_output_device|status < 0' ; }
case "${1:-}" in
  import) "$G" --headless --path . --import 2>&1 | grep -E 'ERROR|WARNING|error|Parse|at:' | quiet | head -${2:-40} ;;
  test)
    shift; [ "${1:-all}" = all ] && set -- $(ls tests/test_*.gd | grep -v test_case | xargs -n1 basename | sed 's/\.gd$//')
    # Unthrottled simulation (--fixed-fps), tests side by side, each with its own watchdog.
    rc=0; tmp=$(mktemp -d); pids=()
    for t in "$@"; do ( timeout "${TEST_TIMEOUT:-60}" "$G" --headless --fixed-fps 60 --path . res://tests/runner.tscn -- "$t" >"$tmp/$t" 2>&1; echo $? >"$tmp/$t.rc" ) & pids+=($!); done
    wait "${pids[@]}"
    for t in "$@"; do quiet <"$tmp/$t" | grep -v '^Godot Engine'; c=$(cat "$tmp/$t.rc"); [ "$c" = 0 ] || { rc=1; echo ">>> $t FAILED (exit $c)"; }; done
    rm -rf "$tmp"; exit $rc ;;
  run) shift; exec xvfb-run -a -s "-screen 0 1600x900x24" "$G" --path . --rendering-method mobile "$@" 2>&1 | quiet ;;
  *) echo "usage: g.sh import|test|run"; exit 2 ;;
esac
