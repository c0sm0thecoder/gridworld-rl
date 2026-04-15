# GridWorld RL Project

## Overview
Q-Learning agent for exploring GridWorld environments via API. Maximize rewards across 10 worlds.

## Key Details
- **10 worlds** (0-9), each 40x40 grid = 1600 states
- **World 0** is for testing/practice
- **4 actions**: N, S, E, W
- **Quorum**: Each world traversed at least 5 times by April 30th
- **Scores**: Accumulated until May 7th

## Team
- Team ID: 1506

## Running

```bash
python main.py location              # Get current world/state
python main.py enter <world_id>      # Enter a world (0-9)
python main.py move <world_id> <N|S|E|W>  # Make a move
python main.py explore <world_id> [steps] # Auto-explore with Q-learning
python main.py runs [count]          # Get last N runs with scores
python main.py score                 # Get team score
```

## API Endpoints
1. **GridWorld**: `https://www.notexponential.com/aip2pgaming/api/rl/gw.php`
   - GET: `type=location, teamId` - Get current world/state
   - POST: `type=enter, worldId, teamId` - Enter a world
   - POST: `type=move, worldId, teamId, move` - Make a move

2. **Score**: `https://www.notexponential.com/aip2pgaming/api/rl/score.php`
   - GET: `type=runs, teamId, count` - Get previous runs
   - GET: `type=score, teamId` - Get score

## Rate Limits
- Enter: 1 per 10 minutes
- Move: 1 per 15 seconds

## Q-Learning Parameters
- Alpha (learning rate): 0.2
- Gamma (discount): 0.95
- Epsilon: starts at 1.0, decays to 0.1

## Architecture
- `api_client.py` - API communication (separate endpoints for GW and Score)
- `agent.py` - Q-learning agent with persistence
- `main.py` - CLI entry point
- `q_data/` - Saved Q-values per world (gitignored)

## Dependencies
```bash
pip install python-dotenv requests
```
