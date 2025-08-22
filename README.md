# Hotel ADR Prediction Using Linear Regression from Scratch

This project implements multiple linear regression using batch gradient descent to predict the Average Daily Rate (ADR) of hotel bookings. The entire pipeline is written manually using only NumPy and pandas, without relying on machine learning libraries like Scikit-learn.

## Objective

To predict the ADR (average daily rate) for hotel reservations based on numerical booking and customer-related features. The focus is on understanding how linear regression and gradient descent work under the hood.

## Dataset

The dataset used is `hotel.csv`, which includes real-world hotel booking information such as lead time, stay duration, number of guests, and customer behavior indicators.

## Features Used

Input features:
- `lead_time`
- `stays_in_weekend_nights`
- `stays_in_week_nights`
- `previous_cancellations`
- `adults`
- `children`
- `babies`
- `is_repeated_guest`
- `booking_changes`
- `required_car_parking_spaces`

Target variable:
- `adr` – Average Daily Rate (log-transformed for stability)

## Preprocessing Steps

- Filled missing numeric values with column means
- Removed outliers (`adr` < 0 or > 1000)
- Applied Z-score normalization to features and target
- Used `np.log1p` on `adr` to reduce skewness

## Model Pipeline

- Compute cost using Mean Squared Error (MSE)
- Compute gradients manually
- Update weights and bias using gradient descent
- Train model over multiple iterations
- Transform predictions back to original scale using `expm1`

## Output

- Cost is printed every 10% of training iterations
- Final weights and bias are displayed
- For each example, the predicted and actual `adr` (in original EUR) are printed

## Purpose

This project serves as an educational tool for:
- Understanding how linear regression is built from scratch
- Learning how gradient descent minimizes the loss function
- Reinforcing the importance of preprocessing and normalization

## Note

No external machine learning frameworks were used. Everything is implemented manually using only core Python libraries.
