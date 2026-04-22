What you have achieved so far

I completed the Week 5 checkpoint pipeline for the F1 strategy project. I built separate scripts for (1) extracting data from FastF1, OpenF1, and Ergast, (2) cleaning and merging those sources into one lap-level driver table, and (3) splitting the final dataset into train (2023-2024) and test (2025). I also added source checks and basic feature engineering (lap time in seconds, lap-to-lap deltas, rolling lap pace).

What you are happy with, from your project work so far

I am happy that the full run produces usable train/test getting data from various sources.

What you are struggling with, or what challenges you are facing next 

The main challenge is API reliability and rate limits which can lead to missing enrichment fields. My next challenge is moving to Week 7 targets (defining tire degradation and pit timing labels) with strong evaluation by race/circuit/driver.

Anything else you’d specifically like the course staff to focus on in giving you feedback or advice
I would appreciate feedback on best practices for handling partially missing motorsport API data without biasing model results,
