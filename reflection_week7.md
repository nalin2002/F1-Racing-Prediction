# Week 7 Project Reflection

## What I Have Achieved So Far

So far, I have built a lap-level F1 strategy dataset using FastF1 and OpenF1 data, split it into training data from 2023-2024 and test data from 2025, and started building the Week 7 machine learning models. I implemented a tire degradation regression model to predict the next-lap pace change, and a pit timing classification model to predict whether a driver is likely to pit within the next three laps.

I also fixed an issue with the pit timing target. The clean lap data was removing some pit laps, so the pit labels were not being created correctly. I updated the data preparation step so the pit labels are based on the raw pit-stop schedule instead.

## What I Am Happy With

I am happy that the project now has an end-to-end pipeline from data preparation to model training and saved outputs. The models are still basic, but they give me a working starting point and make the project easier to improve later.

## Challenges I Am Facing

The biggest challenge is making sure the data is reliable and complete. Some data sources do not line up perfectly, and the 2025 test data currently depends on the races available in the local raw data. Pit strategy is also difficult to model because pit stops depend on many things that are hard to capture, such as traffic, safety cars, team strategy, and race context.

Another challenge is deciding how complex the models should be. For now, I used basic Random Forest models so I can first understand the pipeline and results before moving to more advanced models.

## Feedback I Would Like

I would like feedback on whether my target definitions make sense for the project goals, especially the tire degradation target and the pit timing target. I would also like advice on which features would be most useful to add next, such as weather, safety car periods, gaps to nearby cars, or pit lane loss.

I would also appreciate feedback on whether the current model evaluation is enough for this checkpoint, or if I should add more race-specific analysis before improving the model performance.
