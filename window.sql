SELECT posteam, season, week,
       SUM(yards_gained) as week_yards,
       SUM(SUM(yards_gained)) OVER (PARTITION BY posteam, season ORDER BY week) as running_total
FROM plays
WHERE posteam IS NOT NULL AND play_type IN ('run', 'pass')
GROUP BY posteam, season, week
ORDER BY posteam, season, week
LIMIT 20;