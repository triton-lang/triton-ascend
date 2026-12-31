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
if [[ " ${suites[*]} " == *" triton_community_cases "* ]]; then
    echo "community=true" >> "$GITHUB_OUTPUT"
fi

checkout=$(mktemp -d "$RUNNER_TEMP/triton-automation.XXXXXXXX")
echo "checkout=$checkout" >> "$GITHUB_OUTPUT"
cd "$checkout"
git init --quiet
repo_url=https://gitcode.com/TritonAscendTest/TritonAutomation.git
# Keep this private remote on GitCode even if the runner rewrites the GitCode prefix.
git config --local "url.$repo_url.insteadOf" "$repo_url"
git remote add origin "$repo_url"
# The A3 runner's proxy redirects Git traffic to an internal HTTP CDN.
# These local settings also apply to lazy blob fetches during sparse checkout.
git config --local remote.origin.proxy ''
git config --local "http.$repo_url.followRedirects" false
if [[ "$(git remote get-url origin)" != "$repo_url" ]]; then
    echo "Private checkout requires the GitCode HTTPS origin" >&2
    exit 1
fi
git sparse-checkout set --cone -- "${paths[@]}"
export GIT_TERMINAL_PROMPT=0
# Restrict authentication to GitCode, including lazy fetches during checkout.
export GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=credential.helper GIT_CONFIG_VALUE_0=''
export GIT_CONFIG_KEY_1=credential.https://gitcode.com.helper
export GIT_CONFIG_VALUE_1='!f() { if [ "$1" = get ]; then printf "username=oauth2\npassword=%s\n" "$TRITON_AUTOMATION_TOKEN"; fi; }; f'
git fetch --quiet --no-tags --depth=1 --filter=blob:none -- origin "refs/heads/$CASES_BRANCH"
git checkout --quiet --detach FETCH_HEAD
for path in "${paths[@]}"; do
    if [[ ! -d "$path" || -L "$path" ]]; then
        echo "Suite directory missing at the selected revision: $path" >&2
        exit 1
    fi
done
echo "TritonAutomation ($CASES_BRANCH) commit: $(git rev-parse HEAD)" >> "$GITHUB_STEP_SUMMARY"
