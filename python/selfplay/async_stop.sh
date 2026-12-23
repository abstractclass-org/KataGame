#!/bin/bash
# Stops async_start.sh's parts (their systemd scopes, by name; each process gets SIGTERM: self-play exits
# cleanly, a trainer loses only the samples since its last save). Usage: async_stop.sh NAMEPREFIX [PART...]
# With no PART, every running or stopping scope of the run (NAMEPREFIX-*.scope): its parts, whatever their names,
# frozen too, and the failed ones, which can still hold a process (below).
# systemd refuses to stop a frozen scope (systemctl --user freeze: the engine repository's GPU guard, a benchmark's
# pause). A thaw first would let the part run again on a GPU in a bad state, so a frozen scope gets SIGKILL, which
# reaches frozen processes (cgroup v2). Self-play then loses its rows since its last file and RGSC's buffer since its
# last save. Each part writes a .tmp and renames it, so the kill leaves no file half written.
# A process stuck in the GPU driver outlives systemd's last SIGKILL: systemd then ends the scope as failed with the
# process still in its cgroup, and the process keeps its GPU memory until the driver's call returns. Such a part is
# "not stopped", also at a later stop, until its cgroup is empty.
# One line for each part: "stopped NAME", "killed NAME (frozen)", "NAME not running" (its scope was inactive or
# failed, with no process left), or "NAME not stopped (...)", and then the exit code is 1.
{
NAMEPREFIX="$1"; shift
if [[ $# -gt 0 ]]; then
    PARTS="$*"
else
    PARTS=$(systemctl --user list-units "$NAMEPREFIX-*.scope" \
        --state=active,activating,deactivating,reloading,failed --no-legend --plain | awk '{print $1}' \
        | sed -e "s/^$NAMEPREFIX-//" -e 's/\.scope$//')
fi
# A scope is gone when it is inactive or failed (a scope that is not loaded is inactive). One that stops is
# "deactivating" until its processes end.
gone() { [[ "$(systemctl --user show -p ActiveState --value "$1")" =~ ^(inactive|failed)$ ]]; }
# held UNIT: the processes that the ended scope still holds, after up to 5 s for them to go. systemd may forget the
# cgroup of an ended scope: then it is the one that a user's scope gets, in app.slice.
held() {
    local cg pids i
    cg=$(systemctl --user show -p ControlGroup --value "$1")
    [[ -n "$cg" ]] || cg="$(systemctl --user show -p ControlGroup --value app.slice)/$1"
    for i in {1..50}; do
        pids=$(cat "/sys/fs/cgroup$cg/cgroup.procs" 2>/dev/null) && [[ -n "$pids" ]] || return 0
        sleep 0.1
    done
    paste -sd' ' <<< "$pids"
}
# ended NAME LINE: prints LINE for a scope that is gone, or that it still holds a process, and then fails.
ended() {
    local pids
    pids=$(held "$1.scope")
    [[ -z "$pids" ]] && { echo "$2"; return 0; }
    echo "$1 not stopped (its scope ended, but still holds the process $pids after SIGKILL: stuck in a driver's call?)"
    return 1
}
# A freeze that comes during the stop makes systemd refuse it: then the next try kills the frozen scope. The kill
# waits up to 30 s for the scope to end, and is not tried again: a second SIGKILL does nothing.
stop_part() {
    local name="$1" u="$1.scope" try err=""
    gone "$u" && { ended "$name" "$name not running"; return; }
    for try in 1 2 3; do
        if [[ "$(systemctl --user show -p FreezerState --value "$u")" != running ]]; then
            err=$(timeout 30 systemctl --user kill --wait --signal=SIGKILL "$u" 2>&1)
            gone "$u" && { ended "$name" "killed $name (frozen)"; return; }
            break
        fi
        err=$(systemctl --user stop "$u" 2>&1)
        gone "$u" && { ended "$name" "stopped $name"; return; }
    done
    echo "$name not stopped ($(systemctl --user show -p ActiveState -p FreezerState "$u" | paste -sd' ')):" \
        "${err:-it stays active}"
    return 1
}
rc=0
for p in $PARTS; do
    stop_part "$NAMEPREFIX-$p" || rc=1
done
exit $rc
}
