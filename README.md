# RAG with OpenCV for Life Insurance Documents

This demonstration shows how **OpenCV** and **Retrieval-Augmented Generation (RAG)** work together to answer questions from life-insurance policy documents.

## What is OpenCV?

**OpenCV**, or Open Source Computer Vision Library, is a library used to process and improve images.

Insurance documents may be uploaded as scanned pages, photographs, noisy images, or blurred images. These files can be difficult for Optical Character Recognition (OCR) to read directly.

In this application, OpenCV prepares an uploaded policy image by:

1. Converting the image to grayscale.
2. Enlarging small text.
3. Improving contrast.
4. Sharpening blurred character edges.
5. Removing scanner noise.
6. Converting the page into a clear black-and-white image.

The enhanced image is then passed to Tesseract OCR, which converts the image into text.

OpenCV does not answer insurance questions. It improves the document image so that OCR can extract more accurate text.

### OpenCV flow

```text
Scanned policy image
        ↓
Grayscale conversion
        ↓
Contrast enhancement
        ↓
Sharpening and denoising
        ↓
Adaptive thresholding
        ↓
Enhanced image for OCR
```

## What is RAG?

**RAG** stands for **Retrieval-Augmented Generation**. It is a technique that gives a Large Language Model relevant information from trusted documents before asking it to generate an answer.

Instead of asking the model to answer only from its general knowledge, the application first searches the uploaded policy text and retrieves the passages most closely related to the user's question.

In this application, RAG works as follows:

1. Text is extracted from the uploaded policy document.
2. The text is divided into smaller overlapping passages called chunks.
3. TF-IDF converts the chunks into searchable numeric representations.
4. The user's question is converted using the same method.
5. Cosine similarity selects the policy chunks most relevant to the question.
6. The question and retrieved chunks are sent to the hosted language model.
7. The model answers only from the supplied policy evidence.
8. The application displays the retrieved passages so the answer can be reviewed.

### RAG flow

```text
Extracted policy text
        ↓
Split into chunks
        ↓
Create TF-IDF index
        ↓
Receive user question
        ↓
Retrieve relevant policy passages
        ↓
Send question and passages to the LLM
        ↓
Grounded answer with evidence
```

## How OpenCV and RAG work together

OpenCV and RAG handle different parts of the application:

| Technology | Responsibility |
|---|---|
| OpenCV | Improves noisy or blurred policy images |
| OCR | Converts the enhanced policy image into text |
| RAG | Finds the policy passages relevant to a question |
| LLM | Generates an answer using the retrieved passages |

The complete workflow is:

```text
Policy image
    ↓
OpenCV image enhancement
    ↓
OCR text extraction
    ↓
RAG retrieval
    ↓
Relevant policy passages
    ↓
Grounded LLM answer
```

### Example

The user uploads a scanned policy page containing:

```text
A grace period of 31 calendar days follows the premium due date.
```

The user asks:

```text
What is the premium grace period?
```

The application performs these steps:

1. OpenCV enhances the scanned page.
2. OCR extracts `31 calendar days` from the image.
3. RAG retrieves the passage containing the grace-period clause.
4. The language model answers that the grace period is 31 calendar days.

If OCR does not successfully extract `31 calendar days`, RAG cannot retrieve that information. The model should then state that the supplied passages do not specify the answer instead of inventing one.

> This project is an educational demonstration. It does not provide insurance, legal, medical, or financial advice.
