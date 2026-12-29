# Agent Protocol

Each agent is defined by exactly one rejected axiom.

## Message format

```json
{
  "agent": "Copenhagen",
  "rejected": "R",
  "question": "...",
  "reasoning": "...",
  "prediction": {"observable": "...", "value": 0.5},
  "confidence": 0.95
}
