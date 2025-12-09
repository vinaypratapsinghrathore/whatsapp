import streamlit as st
import pandas as pd
import re
import matplotlib.pyplot as plt
from collections import Counter
from wordcloud import WordCloud
import emoji
import nltk
from nltk.corpus import stopwords
import numpy as np

# Download stopwords (first run)
nltk.download('stopwords')

st.set_page_config(
    page_title="WhatsApp Chat Analyzer",
    page_icon="💬",
    layout="wide"
)

st.title("💬 WhatsApp Chat Analysis Dashboard")

st.markdown(
    "Upload your exported WhatsApp **.txt** file (without media) and see full analysis: "
    "_user stats, emojis, wordcloud, activity over time, and more._"
)

uploaded_file = st.file_uploader("📁 Upload exported WhatsApp chat (.txt)", type=["txt"])

# ---------- Helper functions ----------

def parse_chat(text: str) -> pd.DataFrame:
    """
    Parse WhatsApp chat text into a DataFrame with columns:
    Date, Time, Sender, Message
    """
    # Example format: 12/08/2024, 9:12 pm - Vinay: Hello
    pattern = r"(\d{1,2}/\d{1,2}/\d{2,4}),\s(\d{1,2}:\d{2}\s?[apAP][mM])\s-\s([^:]+):\s(.*)"
    messages = re.findall(pattern, text)
    df = pd.DataFrame(messages, columns=["Date", "Time", "Sender", "Message"])
    return df


def preprocess_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert date/time, create datetime and extra features.
    """
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df["Datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"], errors="coerce"
    )
    df = df.dropna(subset=["Datetime"])
    df["Year"] = df["Datetime"].dt.year
    df["Month"] = df["Datetime"].dt.month_name()
    df["Day"] = df["Datetime"].dt.day_name()
    df["Hour"] = df["Datetime"].dt.hour
    return df


def extract_emojis(text):
    return [c for c in text if c in emoji.EMOJI_DATA]


def remove_stopwords(msg):
    stop_words = set(stopwords.words('english'))
    words = msg.lower().split()
    useful = [w for w in words if w.isalpha() and w not in stop_words]
    return useful


# ---------- Main Logic ----------

if uploaded_file is None:
    st.info("👆 Upload a WhatsApp chat `.txt` file to start the analysis.")
else:
    text = uploaded_file.read().decode("utf-8")

    # 1. Parse
    df = parse_chat(text)

    if df.empty:
        st.error("Could not parse the chat. Please check that the file is a valid WhatsApp export.")
    else:
        # 2. Preprocess date/time
        df = preprocess_df(df)

        # 3. Emoji extraction
        df["Emoji_List"] = df["Message"].apply(extract_emojis)

        # 4. Cleaned words for NLP/wordcloud
        df["Cleaned_Words"] = df["Message"].apply(remove_stopwords)

        # ---------- Top section: Basic Stats ----------
        st.subheader("📊 Basic Statistics")

        total_messages = len(df)
        total_users = df["Sender"].nunique()

        # total emojis
        all_emojis = []
        for lst in df["Emoji_List"]:
            all_emojis.extend(lst)
        total_emojis = len(all_emojis)

        # total words
        all_words = []
        for lst in df["Cleaned_Words"]:
            all_words.extend(lst)
        total_words = len(all_words)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Messages", total_messages)
        c2.metric("Total Users", total_users)
        c3.metric("Total Emojis", total_emojis)
        c4.metric("Total Clean Words", total_words)

        # ---------- New: Highlights (Most active user & day) ----------
        st.subheader("🏆 Highlights")

        most_active_user = df["Sender"].value_counts().idxmax()
        most_active_day = df["Day"].value_counts().idxmax()

        h1, h2 = st.columns(2)
        h1.metric("Most Active User", most_active_user)
        h2.metric("Most Active Day", most_active_day)

        # ---------- New: Download cleaned CSV ----------
        st.subheader("📥 Download Cleaned Data")
        csv_data = df.to_csv(index=False)
        st.download_button(
            label="⬇ Download cleaned chat as CSV",
            data=csv_data,
            file_name="whatsapp_cleaned.csv",
            mime="text/csv"
        )

        # ---------- Filter by user (optional) ----------
        st.subheader("👥 Filter by User")
        users = ["All"] + sorted(df["Sender"].unique().tolist())
        selected_user = st.selectbox("Select a user (optional)", users)

        if selected_user != "All":
            df_view = df[df["Sender"] == selected_user].copy()
        else:
            df_view = df.copy()

        st.write(f"Showing data for: **{selected_user}**")

        # ---------- Messages per user ----------
        st.subheader("📌 Messages per User")
        user_counts = df["Sender"].value_counts()
        st.bar_chart(user_counts)

        # ---------- Time-based Analysis ----------
        st.subheader("⏱ Chat Activity Over Time")

        # Messages per day
        daily_msgs = df_view.groupby(df_view["Datetime"].dt.date).size()
        st.write("**Messages per Day**")
        fig1, ax1 = plt.subplots(figsize=(8, 3))
        if not daily_msgs.empty:
            daily_msgs.plot(ax=ax1)

        ax1.set_xlabel("Date")
        ax1.set_ylabel("Message Count")
        ax1.set_title("Messages per Day")
        st.pyplot(fig1)

        # Messages by hour
        st.write("**Messages by Hour of Day**")
        hourly_msgs = df_view.groupby("Hour").size()
        fig2, ax2 = plt.subplots(figsize=(6, 3))
        if not hourly_msgs.empty:
            hourly_msgs.plot(kind="bar", ax=ax2)

        ax2.set_xlabel("Hour (0–23)")
        ax2.set_ylabel("Message Count")
        ax2.set_title("Messages by Hour")
        st.pyplot(fig2)

        # Messages by weekday
        st.write("**Messages by Day of Week**")
        day_msgs = df_view["Day"].value_counts()
        fig3, ax3 = plt.subplots(figsize=(6, 3))
        if not day_msgs.empty:
            day_msgs.plot(kind="bar", ax=ax3)

        ax3.set_xlabel("Day")
        ax3.set_ylabel("Message Count")
        ax3.set_title("Messages by Day")
        st.pyplot(fig3)

        # ---------- Emoji Analysis ----------
        st.subheader("😀 Emoji Analysis")

        emoji_counts = Counter(all_emojis)
        if emoji_counts:
            most_common_emoji = emoji_counts.most_common(10)
            emoji_df = pd.DataFrame(most_common_emoji, columns=["Emoji", "Count"])

            fig4, ax4 = plt.subplots(figsize=(6, 3))
            ax4.bar(emoji_df["Emoji"], emoji_df["Count"])
            ax4.set_title("Top Emojis Used")
            ax4.set_xlabel("Emoji")
            ax4.set_ylabel("Count")
            st.pyplot(fig4)

            st.write("Top Emojis:")
            st.dataframe(emoji_df)
        else:
            st.info("No emojis found in this chat.")

        # ---------- WordCloud + Top 10 Words ----------
        st.subheader("☁ Most Frequent Words (WordCloud & Top Words)")

        if all_words:
            # WordCloud
            wc = WordCloud(width=600, height=400, background_color='white').generate(" ".join(all_words))
            st.image(wc.to_array(), use_container_width=True)

            # New: Top 10 most common words table
            word_counts = Counter(all_words)
            top_words = word_counts.most_common(10)
            top_words_df = pd.DataFrame(top_words, columns=["Word", "Count"])
            st.write("🔝 Top 10 Most Used Words")
            st.dataframe(top_words_df)
        else:
            st.info("Not enough text data to generate a wordcloud or top words.")
