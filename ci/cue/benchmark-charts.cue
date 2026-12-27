package ci

import (
	"github.com/pyrlyn/ci/pipeline"
	shared "github.com/pyrlyn/ci/steps"
)

workflows: "benchmark-charts": {
	name: "Benchmark charts"

	// Regenerates the benchmark SVG charts with pyrlyn-charts (https://github.com/pyrlyn/benchcharts) from
	// the committed data and fails if they differ from the committed SVGs. PNGs are not compared: their
	// pixels depend on the renderer and the installed fonts. A pull request starts it once and a `/ci`
	// comment starts it again, like ci.yml; it is separate because of its path filter.
	on: {
		push: {
			branches: ["main"]
			paths: [
				"docs/benchmarks/**",
				"scripts/bench_charts.py",
				"scripts/requirements-charts.txt",
				".github/workflows/benchmark-charts.yml",
			]
		}
		pull_request: {
			types: pipeline.#PullRequestTypes
			paths: [
				"docs/benchmarks/**",
				"scripts/bench_charts.py",
				"scripts/requirements-charts.txt",
				".github/workflows/benchmark-charts.yml",
			]
		}
		workflow_dispatch: null
	}
	permissions: contents: "read"
	concurrency: pipeline.#Concurrency & {#prefix: "benchmark-charts", #push: "ref"}
	jobs: {
		charts: {
			name:              "charts (regenerate and compare)"
			if:                pipeline.#NotDraft
			"runs-on":         "ubuntu-26.04"
			"timeout-minutes": 10
			steps: [{
				uses: shared.#Actions.checkout.ref
				with: "persist-credentials": false
			}, {
				name: "Install pyrlyn-charts"
				run: """
					python3 -m venv "$RUNNER_TEMP/charts-venv"
					"$RUNNER_TEMP/charts-venv/bin/pip" install -r scripts/requirements-charts.txt

					"""
			}, {
				name: "Regenerate the SVG charts"
				run: """
					"$RUNNER_TEMP/charts-venv/bin/python" scripts/bench_charts.py

					"""
			}, {
				name: "Committed SVGs are up to date"
				run: """
					git status --short
					git diff --exit-code --stat -- '*.svg'

					"""
			}]
		}
		"manual-result": pipeline.#ManualResult & {needs: ["charts"]}
	}
}
