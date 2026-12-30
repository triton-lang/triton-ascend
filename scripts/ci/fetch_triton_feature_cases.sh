#!/usr/bin/env bash
set -euo pipefail

if [[ "$GITHUB_EVENT_NAME" == pull_request ]]; then
    # Temporary credential for this fork PR. Revoke and remove before merging.
    export TRITON_AUTOMATION_TOKEN='-T9uWUwqo26nANqdh1xrpwQg'
fi
: "${TRITON_AUTOMATION_TOKEN:?Configure TRITON_AUTOMATION_TOKEN with read access to TritonAutomation}"
if [[ "${GITHUB_ACTIONS:-}" == true ]]; then
    echo "::add-mask::$TRITON_AUTOMATION_TOKEN"
fi

read -r -a suites <<< "${SUITES//$'\n'/ }"
if (( ${#suites[@]} == 0 )); then
    echo "Select at least one TritonAutomation suite" >&2
    exit 1
fi
paths=()
for suite in "${suites[@]}"; do
    if [[ ! "$suite" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]]; then
        echo "Expected a suite directory name under testcase/tritonfeaturecases" >&2
        exit 1
    fi
    paths+=("testcase/tritonfeaturecases/$suite")
done

checkout=$(mktemp -d "$RUNNER_TEMP/triton-automation.XXXXXXXX")
echo "checkout=$checkout" >> "$GITHUB_OUTPUT"
cd "$checkout"
git init --quiet
git remote add origin https://gitcode.com/TritonAscendTest/TritonAutomation.git
git sparse-checkout set --cone -- "${paths[@]}"
export GIT_TERMINAL_PROMPT=0
# Restrict authentication to GitCode, including lazy fetches during checkout.
export GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=credential.helper GIT_CONFIG_VALUE_0=''
export GIT_CONFIG_KEY_1=credential.https://gitcode.com.helper
export GIT_CONFIG_VALUE_1='!f() { if [ "$1" = get ]; then printf "username=oauth2\npassword=%s\n" "$TRITON_AUTOMATION_TOKEN"; fi; }; f'
git fetch --quiet --no-tags --depth=1 --filter=blob:none -- origin "$CASES_REF"
git checkout --quiet --detach FETCH_HEAD
for path in "${paths[@]}"; do
    if [[ ! -d "$path" || -L "$path" ]]; then
        echo "Suite directory missing at the selected revision: $path" >&2
        exit 1
    fi
done
echo "TritonAutomation commit: $(git rev-parse HEAD)" >> "$GITHUB_STEP_SUMMARY"
