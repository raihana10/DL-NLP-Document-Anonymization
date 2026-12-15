NLP-Document-Anonymization is a deep learning project designed to help users identify and mask personal information in documents before sharing them. Its goal is to reduce the risk of exposing sensitive details while keeping the text readable.

The project combines named entity recognition (NER) with pattern matching. A bidirectional LSTM trained on the portion of WikiNEuRal will identify people, organizations, and locations in context. Regular expressions will detect email addresses and phone numbers.

The planned interface will let users paste text or upload a plain text file, review highlighted passages, and correct any missed or incorrect detections. Users will decide which details to mask before downloading the edited document.
