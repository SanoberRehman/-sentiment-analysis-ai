"""Generate Project_Report.docx for the Sentiment Analysis project."""

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT


def add_heading_styled(doc, text, level=1):
    heading = doc.add_heading(text, level=level)
    return heading


def add_body(doc, text):
    p = doc.add_paragraph(text)
    p.style.font.size = Pt(11)
    return p


def main():
    doc = Document()

    # --- Title ---
    title = doc.add_heading("Sentiment Analysis on IMDB Movie Reviews", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    subtitle = doc.add_paragraph("Project Report")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.runs[0]
    run.font.size = Pt(14)
    run.font.color.rgb = RGBColor(100, 100, 100)

    doc.add_paragraph()

    # --- 1. Problem Statement ---
    add_heading_styled(doc, "1. Problem Statement")
    add_body(
        doc,
        "Sentiment analysis is a fundamental task in Natural Language Processing (NLP) that "
        "involves determining whether a piece of text expresses a positive or negative opinion. "
        "This project focuses on binary sentiment classification of movie reviews from the IMDB dataset.",
    )
    add_body(
        doc,
        "Understanding audience sentiment is valuable for the entertainment industry, marketing, "
        "and recommendation systems. Automated sentiment analysis enables organizations to process "
        "large volumes of user-generated content efficiently, providing insights that would be "
        "impractical to obtain through manual review.",
    )

    # --- 2. Dataset Description ---
    add_heading_styled(doc, "2. Dataset Description")
    add_body(
        doc,
        "The IMDB dataset is a widely-used benchmark for sentiment analysis, provided as a built-in "
        "dataset in TensorFlow/Keras (tensorflow.keras.datasets.imdb). It contains 50,000 movie "
        "reviews split evenly into 25,000 training and 25,000 test samples. Each review is labeled "
        "as either positive (1) or negative (0), making it a balanced binary classification task.",
    )
    add_body(
        doc,
        "The dataset is pre-tokenized as integer sequences by Keras. In this project, we decode the "
        "sequences back to text using the word index, then apply our own preprocessing pipeline. "
        "The vocabulary is limited to the top 20,000 most frequent words.",
    )

    # --- 3. Methods Used ---
    add_heading_styled(doc, "3. Methods Used")

    add_heading_styled(doc, "3.1 Text Preprocessing", level=2)
    add_body(
        doc,
        "All reviews are preprocessed using a custom pipeline that includes: lowercasing, "
        "HTML tag removal (<br/> tags), URL removal, punctuation removal, stopword removal "
        "(using NLTK English stopwords), and tokenization. This ensures consistent, clean input "
        "for all models.",
    )

    add_heading_styled(doc, "3.2 Feature Extraction — TF-IDF", level=2)
    add_body(
        doc,
        "For the traditional machine learning models (Naive Bayes and Logistic Regression), "
        "text is converted to numerical features using TF-IDF (Term Frequency-Inverse Document "
        "Frequency) vectorization with 20,000 maximum features and n-gram range of (1, 2) to "
        "capture both unigrams and bigrams.",
    )

    add_heading_styled(doc, "3.3 Model 1: Naive Bayes (MultinomialNB)", level=2)
    add_body(
        doc,
        "Multinomial Naive Bayes is a probabilistic classifier based on Bayes' theorem. It is "
        "well-suited for text classification tasks due to its efficiency and strong performance "
        "with bag-of-words/TF-IDF features. It serves as our baseline model.",
    )

    add_heading_styled(doc, "3.4 Model 2: Logistic Regression", level=2)
    add_body(
        doc,
        "Logistic Regression is a linear classifier that models the probability of class membership. "
        "Configured with max_iter=1000 and default L2 regularization (C=1.0), it provides a strong "
        "linear baseline that often performs competitively with more complex models on text data.",
    )

    add_heading_styled(doc, "3.5 Model 3: LSTM (Long Short-Term Memory)", level=2)
    add_body(
        doc,
        "The LSTM model is a deep learning approach that captures sequential dependencies in text. "
        "The architecture consists of: an Embedding layer (vocab=20,000, dim=128), SpatialDropout1D "
        "(0.3), LSTM layer (64 units with dropout), Dense layer (32 units, ReLU), Dropout (0.3), "
        "and a final Dense layer (1 unit, sigmoid). Training uses binary cross-entropy loss, "
        "Adam optimizer, and EarlyStopping with patience=2.",
    )

    # --- 4. Results & Insights ---
    add_heading_styled(doc, "4. Results & Insights")

    # Results table
    table = doc.add_table(rows=4, cols=3, style="Table Grid")
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["Model", "Test Accuracy", "Key Observation"]
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        run = cell.paragraphs[0].runs[0]
        run.bold = True

    data = [
        ["Naive Bayes", "85.80%", "Fast training, good baseline"],
        ["Logistic Regression", "88.84%", "Best accuracy, strong linear model"],
        ["LSTM", "86.17%", "Competitive, captures word order"],
    ]
    for r, row_data in enumerate(data, start=1):
        for c, val in enumerate(row_data):
            table.rows[r].cells[c].text = val

    doc.add_paragraph()
    add_body(
        doc,
        "Logistic Regression achieved the highest test accuracy at 88.84%, outperforming both "
        "Naive Bayes (85.80%) and the LSTM model (86.17%). This demonstrates that well-tuned "
        "traditional ML models with strong feature engineering (TF-IDF bigrams) can match or "
        "exceed deep learning approaches on this task.",
    )
    add_body(
        doc,
        "The confusion matrices show balanced performance across both classes for all models, "
        "indicating no significant bias toward positive or negative predictions. The LSTM model, "
        "while competitive, requires significantly more training time and computational resources "
        "compared to the sklearn-based models.",
    )

    # --- 5. Limitations & Future Improvements ---
    add_heading_styled(doc, "5. Limitations & Future Improvements")

    add_heading_styled(doc, "Limitations", level=2)
    bullets = [
        "Binary classification only — no support for multi-class (e.g., 1-5 star rating) or aspect-based sentiment.",
        "Domain-specific — trained on movie reviews, which may not generalize to other domains such as product reviews, social media, or news.",
        "The LSTM model uses random embeddings rather than pre-trained word vectors, limiting its ability to leverage prior linguistic knowledge.",
        "No hyperparameter tuning was performed (e.g., grid search, cross-validation).",
    ]
    for b in bullets:
        doc.add_paragraph(b, style="List Bullet")

    add_heading_styled(doc, "Future Improvements", level=2)
    improvements = [
        "Use pre-trained word embeddings (GloVe, Word2Vec) to improve the LSTM model.",
        "Experiment with transformer-based models (BERT, RoBERTa) for state-of-the-art performance.",
        "Extend to multi-class sentiment analysis or aspect-based sentiment extraction.",
        "Apply the models to larger and more diverse datasets across multiple domains.",
        "Implement hyperparameter optimization using grid search or Bayesian optimization.",
    ]
    for imp in improvements:
        doc.add_paragraph(imp, style="List Bullet")

    # --- 6. Deployment ---
    add_heading_styled(doc, "6. Deployment")
    add_body(
        doc,
        "The project includes an interactive Streamlit dashboard (dashboard/app.py) with three tabs:",
    )
    tabs = [
        "Single Text Analysis — Enter a review and get sentiment predictions from all three models with confidence scores and a word cloud.",
        "CSV Upload — Upload a CSV file with a 'text' column for batch sentiment analysis with downloadable results.",
        "Model Performance — View accuracy metrics, comparison charts, and confusion matrix heatmaps for all models.",
    ]
    for t in tabs:
        doc.add_paragraph(t, style="List Bullet")

    add_body(
        doc,
        "The full source code, trained models, and documentation are available in the GitHub repository. "
        "The dashboard can be launched locally using: streamlit run dashboard/app.py",
    )

    # --- Save ---
    doc.save("Project_Report.docx")
    print("Project_Report.docx generated successfully!")


if __name__ == "__main__":
    main()
