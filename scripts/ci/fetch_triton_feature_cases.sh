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
export GIT_TERMINAL_PROMPT=0
# Restrict authentication to GitCode, including lazy fetches during checkout.
export GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=credential.helper GIT_CONFIG_VALUE_0=''
export GIT_CONFIG_KEY_1=credential.https://gitcode.com.helper
export GIT_CONFIG_VALUE_1='!f() { if [ "$1" = get ]; then printf "username=oauth2\npassword=%s\n" "$TRITON_AUTOMATION_TOKEN"; fi; }; f'
if [[ "${RESOLVE_CASES_REV:-false}" == true ]]; then
    ref=$(git ls-remote --exit-code origin "refs/heads/$CASES_BRANCH")
    revision=${ref%%$'\t'*}
    [[ "$revision" =~ ^[0-9a-f]{40}$ ]]
    echo "revision=$revision" >> "$GITHUB_OUTPUT"
    exit 0
fi

read -r -a directories <<< "$CASE_DIRECTORIES"
(( ${#directories[@]} > 0 ))
paths=()
for directory in "${directories[@]}"; do
    [[ "$directory" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]]
    paths+=("testcase/tritonfeaturecases/$directory")
done
git sparse-checkout set --cone -- "${paths[@]}"
[[ "$CASES_REV" =~ ^[0-9a-f]{40}$ ]]
git fetch --quiet --no-tags --depth=1 --filter=blob:none -- origin "$CASES_REV"
git checkout --quiet --detach FETCH_HEAD
for path in "${paths[@]}"; do
    if [[ ! -d "$path" || -L "$path" ]]; then
        echo "Suite directory missing at the selected revision: $path" >&2
        exit 1
    fi
done
echo "TritonAutomation ($CASES_BRANCH) commit: $(git rev-parse HEAD)" >> "$GITHUB_STEP_SUMMARY"
