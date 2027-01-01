# Fantasy-Premier-League 

## Introduction

Fantasy Premier League (FPL) is a popular online game where players can create their own virtual teams of real-life Premier League footballers and compete with others based on the players' real-life performances in matches. The game allows participants to select and manage a squad of 15 players. The aim of the game is to score as many points as possible by earning points for goals, assists, clean sheets and other performance-based criteria, and making strategic decisions around transfers, formations and captaincy.

The idea is that Mixed integer linear programming (MILP) can be useful in Fantasy Premier League for optimizing team selection and transfer decisions. MILP can be used to optimize transfer decisions by taking into account the potential benefits and costs associated with each transfer (like player performance history, injury status, fixture difficulty, and cost).

## Installation

Firstly, ensure that you have [uv](https://docs.astral.sh/uv/getting-started/installation/) installed.

Install the required packages.
```
uv sync
```

The app also needs the [CBC](https://github.com/coin-or/Cbc) solver: it runs the `cbc` command to solve each plan.

### Mac install

With [Homebrew](https://brew.sh/):

```{bash}
brew update
brew install uv cbc
uv sync
```

Homebrew installs the libraries that CBC needs, such as openblas. Check that the solver starts, which prints its version and exits:

```{bash}
cbc -quit
```

#### Library not loaded

If `cbc` stops with `Library not loaded` (zlib, metis or openblas), or Homebrew refuses to load it `from untrusted tap coin-or-tools/coinor`, it was installed from that older source. Replace it with Homebrew's own version:

```{bash}
brew update
brew untap coin-or-tools/coinor
brew install cbc
cbc -quit
```

`brew untap` lists everything installed from that source and asks before uninstalling it.

In the app, a solver that doesn't start shows up as `The CBC solver did not run`. The reason is a few lines above it in the terminal.

## Usage Example

**Note:** Prior to running this, one should have downloaded the gameweek prediction data and saved it in folder: *data/fpl_review/SEASON/gameweek/GAMEWEEK*.

### Projections CSV Format

The projections CSV files (e.g., `enriched_expected_points_GW1.csv`) should be placed in the `data/projections/` directory and must follow this format:

**Required Columns:**
- `Name` - Player name (string)
- `Position` - Player position: GK, DF, MD, or FW (string)
- `GW{N}` - Expected points for gameweek N (float, one column per gameweek)
- `purchase_price` - Player price in millions (float)
- `selling_price` - Player price in millions (float)

**Sensitivity Analysis columns:**

The Sensitivity Analysis page also needs these columns, which the enriched files have:
- `fpl_id` - Player id in the official FPL API (integer)
- `Team` - Team short name (string)
- `{N}_xMins` - Expected minutes for gameweek N (float, one column per gameweek)
- `{N}_Pts` - Expected points shown next to each player for gameweek N (float)

Each experiment adds random noise to the `GW{N}` columns, and the noise is larger for players with fewer expected minutes. The page reads the season's players, teams and fixtures from the official FPL API, so it needs no other data files.

**Example:**
```csv
Name,Position,GW1,GW2,GW3,GW4,purchase_price,selling_price
Haaland,FW,6.3,6.6,5.6,7.3,15.4,15.2
Saka,MD,5.2,5.2,4.8,5.7,10,10
```

The number of `GW{N}` columns should match the planning horizon. Each row represents a single player with their projected performance across multiple gameweeks.

```{bash}
uv run streamlit run app.py
```

An alternative is to use the Google Colab version [here](https://colab.research.google.com/drive/1izz48YWGfsK0VBnDLlki6gDVvbvHr25I?usp=sharing).

## Acknowledgements

[FPL](https://fantasy.premierleague.com/) - Official data on player ownership, chips used etc.

[FPL Review](https://fplreview.com/) - FPL Predictions

[Forecast-Based Optimization Model for Fantasy Premier League](https://ntnuopen.ntnu.no/ntnu-xmlui/handle/11250/2577003) - Linear Optimization model

[sertalpbilal/FPL-Optimization-Tools](https://github.com/sertalpbilal/FPL-Optimization-Tools) - Tutorials and recipes to use optimization for winning Fantasy Premier League

[livefpl.net](https://www.livefpl.net/elite) - Best 1000 Managers of All Time

[vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) - Historical FPL data

## Contribute

To build on this tool, please fork it and make pull requests. Or simply send me some suggestions !

## Authors

* **Paul Fournier** - *Initial work* - [Fournierp](https://github.com/Fournierp)
