#!/bin/sh
# Effective CPU + RAM available to this process, cgroup-aware (v1 and v2).

# A shared pool selects its profile inside the job container. Only dedicated
# comparison jobs have a matrix fallback before the pools are joined.
ci_resource_profile() {
    profile=${TRITON_CI_RESOURCE_PROFILE:-${MATRIX_RESOURCE_PROFILE:-legacy}}
    case "$profile" in
        legacy|karc) ;;
        *) echo "Unknown CI resource profile: $profile" >&2; return 1 ;;
    esac
    if [ -n "${MATRIX_RESOURCE_PROFILE:-}" ] && [ "$profile" != "$MATRIX_RESOURCE_PROFILE" ]; then
        echo "Container profile $profile conflicts with dedicated runner profile $MATRIX_RESOURCE_PROFILE" >&2
        return 1
    fi
    echo "$profile"
}

cg_cpus() {
    quota=max; period=100000
    if [ -r /sys/fs/cgroup/cpu.max ]; then                      # cgroup v2
        read -r quota period < /sys/fs/cgroup/cpu.max
    elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then       # cgroup v1
        quota=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)
        period=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
        [ "$quota" = "-1" ] && quota=max
    fi
    affinity=$(nproc)                                           # honours cpuset/taskset
    [ "$quota" = max ] && { echo "$affinity"; return; }
    n=$(( (quota + period - 1) / period ))                      # ceil
    [ "$n" -lt 1 ] && n=1
    [ "$n" -lt "$affinity" ] && echo "$n" || echo "$affinity"
}

cg_mem_bytes() {
    lim=
    [ -r /sys/fs/cgroup/memory.max ] && lim=$(cat /sys/fs/cgroup/memory.max)
    [ -z "$lim" ] && [ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ] &&
        lim=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes)
    host=$(awk '/^MemTotal:/ {printf "%.0f\n", $2 * 1024}' /proc/meminfo)
    [ -z "$lim" ] || [ "$lim" = max ] && { echo "$host"; return; }
    [ "$lim" -gt "$host" ] && echo "$host" || echo "$lim"       # catches v1's unlimited sentinel
}

# Bound native compilation by the CPU budget and 2500 MiB per compiler process.
cg_build_jobs() {
    jobs=$1
    mem_jobs=$(( $2 / (2500 * 1024 * 1024) ))
    [ "$jobs" -gt "$mem_jobs" ] && jobs=$mem_jobs
    [ "$jobs" -gt 32 ] && jobs=32
    [ "$jobs" -lt 1 ] && jobs=1
    echo "$jobs"
}
