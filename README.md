# European-Travel-Optimizer
# EuroMizer

**European Travel Recommendation and Route Optimization**

**Created by Dominic Mauro**  
Data Analytics Student, Seton Hill University

> Go experience it.

## Live Application

[Launch EuroMizer](https://euromizer.streamlit.app/)

## Project Overview

EuroMizer is an interactive travel recommendation system that helps users discover European destinations based on visual preferences, stated travel interests, written priorities, dates, budget, and preferred number of destinations.

Instead of asking users to choose cities only by name, EuroMizer presents travel images across three ranking rounds. The application converts those rankings into a User Preference Vector and compares it with destination profiles created from European travel-image embeddings. It then recommends destinations, constructs a multi-city itinerary, and estimates trip costs.

This project was completed as my Data Analytics capstone at Seton Hill University.

## Main Features

- Collects a traveler profile, dates, budget, travel pace, interests, and must-see cities
- Uses three rounds of image ranking to learn visual travel preferences
- Adapts the third image round based on the first two rounds
- Creates a User Preference Vector from CLIP image embeddings
- Compares users with 20 European destination profiles using cosine similarity
- Incorporates stated interests and parsed written preferences
- Ranks destinations with a transparent scoring formula
- Allocates nights and constructs a multi-city route
- Retrieves RouteStack sandbox flight and hotel results when available
- Uses labeled historical or rule-based estimates when live inventory is unavailable
- Stores authorized user-session, recommendation, itinerary, and feedback data in Supabase
- Supports post-deployment analysis in Power BI

## How the Recommendation System Works

### 1. Image Embeddings

Each travel image is represented by a 512-dimensional CLIP embedding. Images with similar visual content and atmosphere are positioned closer together in the embedding space.

### 2. User Preference Vector

The application assigns ranking weights to the images selected by the user. It calculates a weighted average of their embeddings and normalizes the result:

\[
UPV = \frac{\sum_i w_iE_i}{\left\|\sum_i w_iE_i\right\|}
\]

Where:

- `E_i` is the embedding of a ranked image
- `w_i` is the weight associated with its ranking
- `UPV` is the normalized User Preference Vector

### 3. Destination Profiles

Each destination profile is constructed by averaging and normalizing the CLIP embeddings of the images belonging to that destination. The completed dataset contains profiles for 20 European destinations.

### 4. Destination Scoring

The User Preference Vector is compared with every destination profile using cosine similarity. The final destination score combines:

- Visual similarity
- Explicit-interest alignment
- Parsed written-preference alignment
- Must-see-city preference

The scoring weights are transparent design decisions. They were not statistically learned from user outcomes.

### 5. Itinerary and Pricing

The highest-scoring destinations are passed into the itinerary system, which considers:

- Travel dates
- Total trip length
- Requested number of destinations
- Travel pace
- Must-see cities
- Route efficiency
- Minimum and maximum night constraints

Pricing can combine RouteStack sandbox inventory with clearly labeled fallback estimates. All prices are planning estimates and are not guaranteed booking prices.

## Analytical Pipeline

The project followed this general workflow:

1. Collected reusable European destination images
2. Generated image metadata with Qwen
3. Processed metadata in batches
4. Created CLIP image embeddings
5. Compared possible K-means cluster counts
6. Selected an 11-cluster solution
7. Identified representative cluster images
8. Used PCA to visualize the embedding space
9. Built destination-level embedding profiles
10. Developed the Streamlit application
11. Connected RouteStack pricing and fallback logic
12. Connected Supabase for data collection
13. Analyzed user-testing results in Power BI

The first two PCA components explain **11.49% of total variance**, so the PCA figure is treated as a limited two-dimensional visualization rather than complete proof of cluster separation. Considerable overlap remains between clusters.

## Project Structure
European-Travel-Optimizer/
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── .streamlit/
│   └── config.toml
├── app_data/
│   ├── adaptive_candidates.csv
│   ├── adaptive_candidate_embeddings.npy
│   ├── destination_profiles.csv
│   ├── destination_embeddings.npy
│   ├── destination_airports.csv
│   └── selection_images.csv
├── assets/
│   ├── adaptive_candidates/
│   └── selection_images/
├── docs/
│   └── image_attribution.csv
├── local_analysis/
│   ├── clustering/
│   ├── embeddings/
│   ├── pca/
│   └── qwen/
├── src/
│   ├── database.py
│   ├── itinerary.py
│   ├── preference.py
│   ├── pricing.py
│   ├── recommendation.py
│   └── text_parser.py
└── tests/
