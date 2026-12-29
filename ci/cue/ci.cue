package ci

import (
	"github.com/pyrlyn/ci/pipeline"
	shared "github.com/pyrlyn/ci/steps"
)

// Order: the formatter check, then Linux, then Windows, macOS and SonarCloud (sonarcloud.yml). A
// failed job stops the rest.
// A pull request starts CI once, when it is opened or marked ready for review; drafts and later
// pushes start nothing. Comment `/ci` or `run ci` on the pull request to run it for the last commit
// (ci-command.yml). GitHub does not count such a run on the pull request, so `manual-result` copies
// its result to the commit. benchmark-charts.yml follows the same rules in a run of its own, because
// it starts only when the charts change.
workflows: ci: {
	name: "CI"
	on: {
		push: branches:      ["main"]
		pull_request: types: pipeline.#PullRequestTypes
		workflow_dispatch: null
	}

	// A pull request and the manual runs on its branch share a group, so a new run replaces the old one.
	concurrency: pipeline.#Concurrency & {#push: "ref"}
	permissions: contents: "read"
	jobs: {
		workflows: pipeline.#Generated
		fmt: {
			name:              "fmt"
			if:                pipeline.#NotDraft
			"runs-on":         "ubuntu-latest"
			"timeout-minutes": 10
			steps: [{
				uses: shared.#Actions.checkout.ref
				with: "persist-credentials": false
			}, {
				uses: shared.#Actions.mise.ref
				with: version: "2026.12.15"
			}, {
				run: "zig build fmt-check"
			}]
		}
		linux: {
			name:              "test (ubuntu-latest)"
			needs:             ["workflows", "fmt"]
			"runs-on":         "ubuntu-latest"
			"timeout-minutes": 30
			permissions: {
				contents: "read"
				actions:  "write" // cancel the run on failure
			}
			steps: [{
				uses: shared.#Actions.checkout.ref
			}, {
				uses: shared.#Actions.mise.ref
				with: version: "2026.12.15"
			}, {
				run: "zig version"
			}, {
				run: "zig build test --summary all"
			}, {
				run: "zig build test-x86-32 --summary all"
			}, {
				run: "zig build test-capi -Dtarget=x86-linux-musl --summary all"
			}, {
				run: "zig build lib -Dx86-features=sse4_2,popcnt,avx2"
			}, {
				name: "Install qemu-user (RISC-V execution tests)"
				run:  "sudo apt-get update -q && sudo apt-get install -y -q qemu-user"
			}, {
				run: "zig build test-riscv64 -fqemu --summary all"
			}, {
				run: "zig build test-bc2jit e2e-bc2jit -Dtarget=riscv64-linux-musl -fqemu --summary all"
			}, {
				name: "Cancel whole run on failure"
				if:   "failure()"
				env: GH_TOKEN: "${{ github.token }}"
				run: "gh run cancel ${{ github.run_id }} --repo ${{ github.repository }}"
			}]
		}
		test: {
			name:              "test (${{ matrix.os }})"
			needs:             "linux"
			"runs-on":         "${{ matrix.os }}"
			"timeout-minutes": 30
			permissions: {
				contents: "read"
				actions:  "write" // cancel the run on failure
			}
			strategy: {
				"fail-fast": true
				matrix: os: ["windows-latest", "macos-latest"]
			}
			steps: [{
				uses: shared.#Actions.checkout.ref
			}, {
				uses: shared.#Actions.mise.ref
				with: version: "2026.12.15"
			}, {
				run: "zig version"
			}, {
				run: "zig build test --summary all"
			}, {
				name:  "Cancel whole run on failure"
				if:    "failure()"
				shell: "bash"
				env: GH_TOKEN: "${{ github.token }}"
				run: "gh run cancel ${{ github.run_id }} --repo ${{ github.repository }}"
			}]
		}
		sonar: {
			needs: "linux"
			// SonarCloud analyses pull requests to main only.
			if: "github.event_name != 'pull_request' || github.base_ref == 'main'"
			permissions: contents: "read"
			uses: "./.github/workflows/sonarcloud.yml"
			secrets: SONAR_TOKEN: "${{ secrets.SONAR_TOKEN }}"
		}
		"manual-result": pipeline.#ManualResult & {needs: ["workflows", "fmt", "linux", "test", "sonar"]}
	}
}
