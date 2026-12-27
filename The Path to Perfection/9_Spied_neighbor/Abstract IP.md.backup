# Add Abstract IP Intelligence to this project

Inspect the existing repository to identify its language and framework before changing files. Then implement one focused IP Intelligence integration that follows the project's production patterns.

## Product context
- API reference: https://docs.abstractapi.com/api/ip-intelligence
- Endpoint: https://ip-intelligence.abstractapi.com/v1/
- Input parameter: ip_address
- Secret environment variable: ABSTRACT_IP_INTELLIGENCE_API_KEY
- Sample input: 73.162.0.1

## What to build
1. Add a server-only client module for Abstract IP Intelligence.
2. Read the API key from ABSTRACT_IP_INTELLIGENCE_API_KEY. Never expose it in browser code, logs, committed files, or agent chat.
3. Validate the input before making a request.
4. Add a 10-second timeout and clear handling for invalid input, authentication errors, rate limits, and upstream failures.
5. Return a typed, minimal result to the application. Preserve unknown and unavailable values instead of guessing.
6. Connect the client to one existing server route or function. If none is appropriate, add one small server-only example and explain how to call it with 73.162.0.1.
7. Use the repository's existing secret workflow. If it uses a local environment file, keep that file ignored by Git and add only a placeholder for ABSTRACT_IP_INTELLIGENCE_API_KEY. Never ask me to paste the real key into the agent chat.
8. Add focused tests with mocked network responses. Do not call the live API in tests.
9. Run the repository's existing formatter, type checks, and relevant tests.

## Working rules
- Reuse the repository's package manager, request library, patterns, and file layout.
- Install a dependency only if the repository needs it.
- Do not change unrelated files.
- Do not create an MCP server, skill, bundle, or deployment.
- Stop and explain any missing choice that would materially change the implementation.

When you finish, summarize the files changed, the verification you ran, and the one command I should use to try the integration.