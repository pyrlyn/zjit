package ci

import (
	shared "github.com/pyrlyn/ci/steps"
)

// Called by ci.yml after the tests; it can also be started by hand.
workflows: sonarcloud: {
	name: "SonarCloud"
	on: {
		workflow_call: secrets: SONAR_TOKEN: {
			// Pull requests from forks and Dependabot do not get it; the job skips them.
			required: false
		}
		workflow_dispatch: null
	}
	permissions: contents: "read"
	concurrency: {
		group:                "sonar-${{ github.event_name == 'push' && github.sha || github.event.pull_request.number || github.ref }}"
		"cancel-in-progress": "${{ github.event_name == 'pull_request' }}"
	}
	jobs: analysis: {
		// Fork and Dependabot PRs do not receive the organization token. Never use pull_request_target.
		if:                "github.actor != 'dependabot[bot]' && (github.event_name != 'pull_request' || (github.event.pull_request.head.repo.full_name == github.repository && github.event.pull_request.user.login != 'dependabot[bot]' && !github.event.pull_request.draft))"
		"runs-on":         "ubuntu-latest"
		"timeout-minutes": 20
		steps: [{
			uses: shared.#Actions.checkout.ref
			with: {
				"fetch-depth":         0
				"persist-credentials": false
			}
		}, {
			name: "SonarCloud scan"
			uses: shared.#Actions.sonar.ref
			env: SONAR_TOKEN: "${{ secrets.SONAR_TOKEN }}"
		}]
	}
}
