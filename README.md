# EuroMizer

## AI-Powered European Travel Recommendation and Route Optimization

**Created by Dominic Mauro**  
**Data Analytics Student, Seton Hill University**

> Go experience it.

## Live Application

The deployed Streamlit application is the recommended way to experience the complete system:

### [Launch EuroMizer](https://euromizer.streamlit.app/)

---

## Project Overview

EuroMizer is an interactive European travel recommendation system that helps users identify destinations that align with their visual preferences, stated interests, written priorities, travel dates, budget, and desired number of destinations.

Instead of recommending cities using only a traditional survey, EuroMizer asks users to rank travel images across three rounds. The application converts those image rankings into a numerical User Preference Vector and compares it with profiles created for 20 European destinations. It then recommends destinations, constructs a multi-city itinerary, allocates nights, and estimates the cost of the trip.

EuroMizer was created as my Data Analytics capstone project at Seton Hill University. The project demonstrates the complete development of an analytics product, including image collection, artificial-intelligence-assisted metadata generation, machine learning, recommendation scoring, interface development, API integration, database design, deployment, user testing, and Power BI analysis.

---

## Project Objectives

EuroMizer was designed to answer the following question:

> How can visual travel preferences, directly stated interests, written priorities, and practical trip constraints be combined to create personalized European destination recommendations?

The intended users are students and young travelers who may know the type of experience they want but may not know which European destinations best match those preferences.

---

## Main Features

EuroMizer includes the following functionality:

- Traveler profile and trip-planning questionnaire
- Travel dates and total budget input
- Desired number of destinations
- Travel-pace selection
- Explicit travel-interest selection
- Must-see-city input
- Written travel-priority input
- Three-stage image-ranking experience
- Adaptive third image round
- CLIP-based visual preference modeling
- Destination recommendations for 20 European locations
- Transparent destination-scoring logic
- Multi-city route construction
- Night allocation for each destination
- RouteStack sandbox flight and hotel pricing
- Clearly labeled estimated-pricing fallbacks
- Pricing-request caching
- Budget breakdowns
- Supabase session and feedback storage
- Power BI analysis of user-testing behavior

---

## How the System Works

### 1. Traveler Profile

The user begins by entering information such as:

- Name
- Budget
- Travel dates
- Number of desired destinations
- Travel pace
- Explicit travel interests
- Must-see cities
- Additional comments or travel priorities
- Cabin preference and other information needed for pricing

These responses provide the practical constraints used later in the recommendation, itinerary, and pricing processes.

### 2. Three-Stage Image Ranking

Users complete three image-ranking rounds.

In the first two rounds, users rank fixed sets of representative travel images. These images were selected from the image clusters developed during the analytical stage of the project.

The first two rounds create a preliminary representation of the user’s visual travel preferences.

The third round is adaptive. EuroMizer compares the preliminary User Preference Vector with a pool of candidate-image embeddings and selects relevant images that can refine the preference profile. The selection process also removes images already displayed and filters visually repetitive candidates so that users do not repeatedly see identical or nearly identical scenes.

### 3. CLIP Image Embeddings

Each travel image is represented by a 512-dimensional CLIP embedding.

An embedding is a numerical representation of an image’s visual content. Images with similar subjects, environments, colors, composition, and overall atmosphere tend to have more similar embedding vectors.

The project uses the following CLIP model:

`openai/clip-vit-base-patch32`

### 4. User Preference Vector

EuroMizer assigns greater importance to images that the user ranks more highly. It combines the embeddings of the ranked images into a weighted average and normalizes the result:

\[
UPV =
\frac{\sum_i w_iE_i}
{\left\|\sum_i w_iE_i\right\|}
\]

Where:

- \(E_i\) is the CLIP embedding for image \(i\)
- \(w_i\) is the weight associated with the user’s ranking
- \(UPV\) is the normalized User Preference Vector

The final vector represents the visual travel characteristics that received the strongest rankings from the user.

### 5. Destination Profiles

A destination profile was created for each of the 20 European destinations in the project.

Each profile was developed by:

1. Collecting the embeddings of images associated with the destination
2. Averaging those embeddings
3. Normalizing the resulting destination vector
4. Summarizing the destination’s image categories and metadata

The completed profiles include between 51 and 96 images per destination and have normalized vector lengths of approximately 1.0.

### 6. Cosine Similarity

The User Preference Vector is compared with every destination vector using cosine similarity.

Because both vectors are normalized, their dot product produces the cosine-similarity value:

\[
VisualSimilarity =
UPV \cdot DestinationVector
\]

A higher value indicates that the destination’s visual profile is more closely aligned with the user’s ranked image preferences.

### 7. Destination Scoring

The final destination score combines several preference signals:

\[
DestinationScore =
w_vV + w_iI + w_tT + w_mM
\]

Where:

- \(V\) represents visual cosine similarity
- \(I\) represents explicit-interest alignment
- \(T\) represents parsed written-preference alignment
- \(M\) represents a must-see-city match
- \(w_v, w_i, w_t,\) and \(w_m\) are the corresponding weights

These weights are transparent system-design decisions. They were not statistically learned from previous user outcomes.

The destination score allows EuroMizer to combine revealed preferences from image rankings with directly stated preferences from the traveler profile.

### 8. Text-Preference Parsing

EuroMizer uses a transparent keyword-based parser to interpret the user’s written travel priorities.

For example, words associated with football, nightlife, nature, museums, landmarks, food, architecture, or waterfront experiences can be mapped to related travel-interest categories.

The parser is intentionally understandable and auditable. However, it is not a full natural-language-understanding model and may miss uncommon phrasing, sarcasm, misspellings, or highly indirect statements.

### 9. Itinerary Construction

After the destinations are ranked, EuroMizer constructs an itinerary using:

- Recommended destination scores
- Must-see-city requirements
- Travel dates
- Total trip length
- Requested number of destinations
- Travel pace
- Minimum and maximum night constraints
- Geographic routing considerations

The itinerary assigns an ordered route and a specific number of nights to each selected destination.

### 10. Pricing

EuroMizer can use RouteStack sandbox inventory for available flight and hotel results.

For multi-city trips, the system separates the pricing into:

- International flights
- Travel between European destinations
- Accommodations
- Local transportation
- Food and activities
- Estimated total trip cost

When compatible RouteStack inventory is unavailable, the application may use clearly labeled fallback estimates. These estimates use route type, destination, trip length, accommodation style, and other trip characteristics to produce a planning estimate.

Live sandbox results and estimated fallbacks are labeled separately. Neither should be interpreted as a guaranteed booking price.

Pricing responses may be cached to reduce unnecessary repeated API requests.

---

## Analytical Development Process

The project followed this general workflow:

1. Defined the travel-recommendation problem
2. Collected reusable European destination images
3. Reviewed image quality and dataset balance
4. Generated structured image metadata with Qwen
5. Processed the metadata in multiple batches
6. Created CLIP image embeddings
7. Compared possible K-means cluster counts
8. Selected an 11-cluster solution
9. Identified representative images near each cluster center
10. Used PCA to visualize the embedding space
11. Built destination-level profiles
12. Developed the Streamlit interface
13. Created the three-stage image-ranking workflow
14. Developed destination-scoring logic
15. Added text-preference parsing
16. Created itinerary and night-allocation logic
17. Connected RouteStack sandbox pricing
18. Developed estimated-pricing fallbacks and caching
19. Connected Supabase for database storage
20. Deployed the application through Streamlit Community Cloud
21. Analyzed user-testing results using Power BI

---

## Image Dataset

The analytical dataset contains 1,656 European destination images across categories including:

- Architecture
- Food and markets
- Landmarks
- Local life
- Nature and parks
- Night scenes
- Skylines and waterfronts
- Streets

The images represent 20 European destinations.

Image collection presented several data-quality challenges, including:

- Unequal image availability across destinations
- Unequal representation across categories
- Visually repetitive images
- Low-quality or ambiguous photographs
- Missing source images
- Different photographic styles
- Possible geographic or cultural bias
- Public-source licensing and attribution requirements

These issues were considered when interpreting the clusters and user-testing results.

---

## Qwen Metadata Generation

Structured descriptive metadata was generated for the image collection using:

`Qwen/Qwen3-VL-2B-Instruct`

The generated fields included examples such as:

- Short description
- Visual category
- Setting
- Time of day
- Weather
- Crowd level
- Dominant colors
- Architectural style
- Natural features
- Activities
- Travel vibe
- Tourism appeal
- Image quality
- Confidence

The image collection was processed in multiple batches because of notebook runtime, memory, and session limitations. Batch outputs were later combined into a consolidated metadata file.

Generated metadata was treated as model-produced descriptive information and may contain inaccuracies or inconsistencies.

---

## K-Means Clustering

K-means clustering was used to group visually similar CLIP embeddings.

Potential cluster counts from 3 through 15 were compared using:

- Silhouette score
- Inertia
- Davies-Bouldin score
- Calinski-Harabasz score
- Cluster-size balance
- Practical interpretability

An 11-cluster solution was selected because it provided the highest tested silhouette score while maintaining a manageable number of image groups for the interface.

The silhouette score remained low, meaning the clusters should not be interpreted as perfectly separated categories. Travel images often contain overlapping visual characteristics, such as architecture, streets, landmarks, nature, and waterfront features within the same image.

---

## PCA Visualization

Principal Component Analysis was used to project the 512-dimensional CLIP embeddings into two dimensions for visualization.

The first two principal components explain:

- Principal Component 1: **6.76%**
- Principal Component 2: **4.73%**
- Total two-dimensional explained variance: **11.49%**

The PCA figure is therefore a limited visual summary of the embedding space. It helps display broad patterns, but it does not preserve all of the information contained in the original 512-dimensional embeddings.

The visible overlap between clusters is expected and should not be interpreted as proof that the clustering process failed.

---

## Technology Stack

### Programming and Analytics

- Python
- pandas
- NumPy
- scikit-learn
- CLIP
- K-means clustering
- Principal Component Analysis
- Cosine similarity

### Interface and Deployment

- Streamlit
- Streamlit Community Cloud
- GitHub
- Visual Studio Code

### Artificial Intelligence

- Qwen vision-language model
- CLIP image embeddings
- Generative AI development assistance

### Database and Reporting

- Supabase
- Power BI
- Power Query
- DAX

### External Pricing

- RouteStack sandbox API
- Historical or rule-based fallback estimates
- Local pricing cache

---

## Project Structure

The primary repository structure is:

```text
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
│   ├── destination_airports.csv
│   ├── destination_embeddings.npy
│   ├── destination_profiles.csv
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
```

Some local analytical files or runtime-generated folders may be excluded from GitHub because of file size, privacy, security, or deployment requirements.

---

## Running the Project

The deployed Streamlit application is the recommended way to evaluate the complete system:

### [Launch EuroMizer](https://euromizer.streamlit.app/)

Running the application locally is intended for developers or evaluators who want to inspect and reproduce the project from the source code.

### 1. Clone the Repository

Open a terminal and run:

```bash
git clone https://github.com/dmauroshu/European-Travel-Optimizer.git
cd European-Travel-Optimizer
```

Because this repository may be private, the user must first be granted access through GitHub.

### 2. Create a Virtual Environment

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install the Required Packages

On macOS or Linux:

```bash
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

On Windows:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure Private Credentials

The complete application uses private Supabase and RouteStack credentials. These credentials are intentionally excluded from the repository.

Create the following local file:

```text
.streamlit/secrets.toml
```

The secret names and values must correspond with those referenced by the application.

Example structure:

```toml
SUPABASE_URL = "your-supabase-url"
SUPABASE_SECRET_KEY = "your-supabase-secret-key"

ROUTESTACK_API_KEY = "your-routestack-api-key"
ROUTESTACK_API_SECRET = "your-routestack-api-secret"
ROUTESTACK_USE_SANDBOX = true
```

Never commit `.streamlit/secrets.toml`, API keys, passwords, database secrets, or authentication tokens to GitHub.

Without separate credentials:

- Supabase database logging may be unavailable
- RouteStack pricing may be unavailable
- The remainder of the application may still be inspected, depending on the active configuration

### 5. Start the Application

On macOS or Linux:

```bash
python3 -m streamlit run app.py
```

On Windows:

```powershell
python -m streamlit run app.py
```

The application normally opens at:

```text
http://localhost:8501
```

---

## Supabase Database

Supabase is used to store authorized application activity for academic evaluation.

Depending on the stage completed by the user, stored information may include:

- Anonymous session identifier
- Traveler-profile selections
- Explicit interests
- Image rankings
- Destination recommendations
- Recommendation scores
- Itinerary information
- Workflow-stage completion
- Feedback responses

The database allows the project to evaluate how users interact with the system and whether directly stated interests align with image-ranking behavior.

The repository does not contain the Supabase secret key or unrestricted database credentials.

---

## Power BI User-Testing Analysis

Post-deployment user-testing data was analyzed in Power BI.

The dashboards examine:

- Total application sessions
- Workflow-stage completion
- Explicit-interest participation
- Most commonly selected travel interests
- Travel-pace selections
- Budget distribution
- Average budgets by interest
- Image-ranking behavior
- Popular image categories
- Popular individual images
- Destination recommendation rankings
- Alignment between stated interests and revealed image preferences

Not every participant completed every stage. Each analysis must therefore be interpreted using the number of applicable observations rather than assuming every result represents the full user sample.

The testing group was a convenience sample and should not be treated as representative of all travelers.

---

## Important Limitations

EuroMizer is a deployed academic prototype and has several limitations:

- The source-image collection may not provide perfectly representative coverage of every destination.
- Some destinations and image categories contain more images than others.
- Publicly sourced images may reflect photographer, platform, geographic, or cultural biases.
- Qwen-generated metadata may contain inaccuracies or inconsistent descriptions.
- K-means assigns every image to a cluster even when the underlying groups overlap.
- The silhouette score is low, indicating limited cluster separation.
- The two-dimensional PCA visualization explains only 11.49% of the total variance.
- Recommendation weights were manually designed rather than statistically learned.
- The text parser relies on keyword rules and may miss unusual language.
- RouteStack sandbox inventory may be incomplete or unavailable for certain routes.
- Sandbox results are not guaranteed production booking offers.
- Fallback prices are estimates and may differ from actual travel prices.
- The route optimizer simplifies real-world transportation decisions.
- The user-testing sample was limited and was not randomly selected.
- Recommendations have not yet been validated using a controlled experimental study.

Users should independently verify all prices, schedules, entry requirements, accommodations, and transportation options before booking travel.

---

## Privacy and Responsible Use

EuroMizer is intended for academic demonstration and travel-planning support.

Users should not enter:

- Credit-card information
- Passport numbers
- Social Security numbers
- Passwords
- Highly sensitive personal information

The application is not a booking platform, financial service, travel agency, or substitute for independent travel research.

---

## Image Attribution

The project uses reusable travel images collected from public sources such as Wikimedia Commons.

Available image-level attribution records are included in:

[`docs/image_attribution.csv`](docs/image_attribution.csv)

The attribution file may contain available information such as:

- Image filename
- Source URL
- Creator or author
- License
- License URL
- Original image page

Anyone reusing the project’s image assets is responsible for reviewing and following the applicable license and attribution requirements.

The repository’s software license does not replace or override the individual licenses attached to image assets.

---

## Security

The following files and credentials must never be committed:

- `.streamlit/secrets.toml`
- `.env`
- API keys
- API secrets
- Supabase secret keys
- RouteStack partner tokens
- Passwords
- Authentication tokens
- Private user data
- Runtime pricing caches containing sensitive request information

The project’s `.gitignore` should include entries similar to:

```gitignore
.streamlit/secrets.toml
.env
.venv/
__pycache__/
*.pyc
.DS_Store
runtime_data/pricing_cache/
```

---

## Project Links

- **Live application:** [EuroMizer](https://euromizer.streamlit.app/)
- **GitHub repository:** [European-Travel-Optimizer](https://github.com/dmauroshu/European-Travel-Optimizer)
- Contact me for Power BI Dashboard or Capstone Report

---

## Author

**Dominic Mauro**  
B.S. Data Analytics  
Seton Hill University  
Class of 2026

- **GitHub:** [dmauroshu](https://github.com/dmauroshu)
- **LinkedIn:** www.linkedin.com/in/dominic-mauro
- **Email:** dominicmauro84@gmail.com

---

## Skills Demonstrated

EuroMizer demonstrates experience with:

- Data collection
- Data cleaning
- Dataset organization
- Image metadata generation
- Batch-processing workflows
- Vector embeddings
- Unsupervised machine learning
- K-means clustering
- Dimensionality reduction
- Cosine similarity
- Recommendation-system design
- Transparent scoring models
- Python application development
- Streamlit interface development
- API authentication and integration
- Pricing fallback design
- Caching
- Relational database integration
- Cloud deployment
- Git and GitHub
- Power Query
- DAX
- Power BI dashboard development
- User-testing analysis
- Technical documentation
- Responsible communication of limitations

---

## AI Use Disclosure

Generative AI was used as a development and documentation assistant during brainstorming, code drafting, debugging, troubleshooting, explanation, and report preparation.

I remained responsible for:

- Selecting the project
- Designing the analytical workflow
- Running the code
- Reviewing and validating outputs
- Deciding which recommendations to implement
- Testing the application
- Verifying reported figures and metrics
- Interpreting the analytical results
- Communicating the project’s limitations accurately

---

## Academic Context

EuroMizer was completed as a Data Analytics capstone project at Seton Hill University.

The project represents an independent, end-to-end analytics workflow beginning with project brainstorming and continuing through data collection, modeling, application development, deployment, user testing, and evaluation.

---

## License

See the [`LICENSE`](LICENSE) file for the repository’s software license.

Individual image assets may be governed by separate licenses documented in [`docs/image_attribution.csv`](docs/image_attribution.csv).
