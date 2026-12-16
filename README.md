# NLP-Document-Anonymization

NLP-Document-Anonymization is a deep learning project that aims to help users mask personal information in French and English documents before sharing them. The goal is to protect privacy while keeping the text readable.

The project will use named entity recognition (NER) to identify people, organizations, and locations in context. A bilingual BiLSTM trained on WikiNEuRal will be compared with a CRF baseline. Regular expressions will detect email addresses and phone numbers.

The planned web interface will let users paste text or upload a `.txt` file, review highlighted passages, and correct mistakes or omissions. Users will choose what to mask before downloading the edited text as a `.txt` file.
