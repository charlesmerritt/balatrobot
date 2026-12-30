# Context Map

## Contexts

- [Balatro RL bot](./bot/CONTEXT.md): the agent that learns to win Balatro runs (policy, simulator, training)

## Relationships

- **Balatro RL bot → BalatroBot framework**: the bot drives the game through the framework's JSON-RPC API
    (`src/lua/endpoints`); the framework itself has no glossary yet.
