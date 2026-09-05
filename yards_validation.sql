WITH team_yards AS (
    SELECT game_id, posteam, SUM(yards_gained) as total_yards
    FROM plays
    WHERE posteam IS NOT NULL AND play_type IN ('run', 'pass')
    GROUP BY game_id, posteam
),
game_comparison AS (
    SELECT g.game_id, g.home_team, g.away_team, g.home_win,
           h.total_yards as home_yards,
           a.total_yards as away_yards
    FROM games g
    JOIN team_yards h ON g.game_id = h.game_id AND g.home_team = h.posteam
    JOIN team_yards a ON g.game_id = a.game_id AND g.away_team = a.posteam
)
SELECT 
    COUNT(*) as total_games,
    SUM(CASE WHEN (home_yards > away_yards AND home_win = 1) OR (away_yards > home_yards AND home_win = 0) THEN 1 ELSE 0 END) as yards_predicted_winner,
    ROUND(100.0 * SUM(CASE WHEN (home_yards > away_yards AND home_win = 1) OR (away_yards > home_yards AND home_win = 0) THEN 1 ELSE 0 END) / COUNT(*), 2) as pct_correct
FROM game_comparison;