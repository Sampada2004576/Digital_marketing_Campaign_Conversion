from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open("model_xgb.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    # ---------------- BASIC INPUTS ----------------
    Age = float(request.form["Age"])
    Income = float(request.form["Income"])

    # Gender encoding
    gender_map = {"Male": 0, "Female": 1}
    Gender_encoded = gender_map[request.form["Gender"]]

    # Engagement
    WebsiteVisits = float(request.form["website_visits"])
    PagesPerVisit = float(request.form["pages_per_visit"])
    TimeOnSite = float(request.form["time_on_site"])
    EmailOpens = float(request.form["email_opens"])
    EmailClicks = float(request.form["email_clicks"])

    # Purchase data
    PreviousPurchases = float(request.form["previous_purchases"])
    LoyaltyPoints = float(request.form["loyalty_points"])

    # ---------------- ONE-HOT ENCODING: Campaign Channel ----------------
    channel = request.form["campaign_channel"]

    channel_cols = {
        "CampaignChannel_PPC": 0,
        "CampaignChannel_Referral": 0,
        "CampaignChannel_SEO": 0,
        "CampaignChannel_Social Media": 0
    }

    if channel == "PPC":
        channel_cols["CampaignChannel_PPC"] = 1
    elif channel == "Referral":
        channel_cols["CampaignChannel_Referral"] = 1
    elif channel == "SEO":
        channel_cols["CampaignChannel_SEO"] = 1
    elif channel == "Social Media":
        channel_cols["CampaignChannel_Social Media"] = 1

    # ---------------- ONE-HOT ENCODING: Campaign Type ----------------
    ctype = request.form["campaign_type"]

    ctype_cols = {
        "CampaignType_Consideration": 0,
        "CampaignType_Conversion": 0,
        "CampaignType_Retention": 0
    }

    if ctype == "Consideration":
        ctype_cols["CampaignType_Consideration"] = 1
    elif ctype == "Conversion":
        ctype_cols["CampaignType_Conversion"] = 1
    elif ctype == "Retention":
        ctype_cols["CampaignType_Retention"] = 1

    # ---------------- EXTRA MODEL FEATURES (DEFAULT = 0) ----------------
    AdSpend = 0
    ClickThroughRate = 0
    ConversionRate = 0
    SocialShares = 0
    OpenRate = 0
    CTOR = 0
    EmailEngagementScore = 0
    CostPerClick = 0
    CostPerConversion = 0
    LoyaltyScore = 0
    PurchaseFrequency = 0
    isReturningCustomer = 0

    # ---------------- FINAL ORDER OF 30 FEATURES ----------------
    features = np.array([[

        Age,
        Gender_encoded,
        Income,
        AdSpend,
        ClickThroughRate,
        ConversionRate,
        WebsiteVisits,
        PagesPerVisit,
        TimeOnSite,
        SocialShares,
        EmailOpens,
        EmailClicks,
        PreviousPurchases,
        LoyaltyPoints,

        # Campaign Channel One-Hot
        channel_cols["CampaignChannel_PPC"],
        channel_cols["CampaignChannel_Referral"],
        channel_cols["CampaignChannel_SEO"],
        channel_cols["CampaignChannel_Social Media"],

        # Campaign Type One-Hot
        ctype_cols["CampaignType_Consideration"],
        ctype_cols["CampaignType_Conversion"],
        ctype_cols["CampaignType_Retention"],

        # Remaining features
        OpenRate,
        CTOR,
        EmailEngagementScore,
        CostPerClick,
        CostPerConversion,
        LoyaltyScore,
        PurchaseFrequency,
        isReturningCustomer
    ]])

    # ---------------- PREDICT ----------------
    prediction = model.predict(features)[0]

    result = "Customer WILL Convert ✔" if prediction == 1 else "Customer will NOT Convert ✖"

    return render_template("index.html", prediction_text=result)


if __name__ == "__main__":
    app.run(debug=True)
