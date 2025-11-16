\# Wikipedia Multimodal RAG Chatbot



<div align="center">



!\[Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge\&logo=python\&logoColor=white)

!\[FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge\&logo=fastapi\&logoColor=white)

!\[Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge\&logo=streamlit\&logoColor=white)

!\[OpenAI](https://img.shields.io/badge/OpenAI-412991?style=for-the-badge\&logo=openai\&logoColor=white)

!\[Pinecone](https://img.shields.io/badge/Pinecone-000000?style=for-the-badge\&logo=pinecone\&logoColor=white)

!\[SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge\&logo=sqlite\&logoColor=white)



\*\*An intelligent question-answering system that retrieves and presents information from Wikipedia with text, images, and structured data.\*\*



\[Features](#features) • \[Demo](#demo) • \[Installation](#installation) • \[Usage](#usage) • \[Architecture](#architecture) • \[API Documentation](#api-documentation)



</div>



---



\## Overview



This project implements a production-ready Retrieval-Augmented Generation (RAG) system that combines the power of large language models with structured knowledge retrieval. Unlike traditional chatbots, this system provides multimodal responses—delivering not just text answers, but also relevant images and tabular data from Wikipedia articles.



\### Key Capabilities



\- \*\*Semantic Search\*\*: Uses OpenAI embeddings and Pinecone vector database for intelligent information retrieval

\- \*\*Multimodal Responses\*\*: Returns text answers enriched with contextual images and structured tables

\- \*\*Source Attribution\*\*: Every answer includes citations and links to original Wikipedia articles

\- \*\*Real-time Processing\*\*: Sub-second response times with efficient caching and indexing

\- \*\*Scalable Architecture\*\*: Microservices design with FastAPI backend and Streamlit frontend



---



\## Demo



\### Chat Interface



!\[Chat Interface](docs/images/chat-interface.png)

\*Interactive chat interface with natural language query processing\*



\### Multimodal Response



!\[Multimodal Response](docs/images/multimodal-response.png)

\*Comprehensive answers with text, images, and structured data tables\*



\### API Documentation



!\[API Documentation](docs/images/api-docs.png)

\*Auto-generated OpenAPI documentation with interactive testing\*



---



\## Features



\### 🔍 Intelligent Retrieval

\- Vector similarity search using OpenAI's `text-embedding-3-small` model

\- Hybrid retrieval combining semantic search with metadata filtering

\- Top-k ranking with configurable similarity thresholds



\### 🤖 Advanced Generation

\- Context-aware responses using GPT-4o-mini

\- Dynamic prompt engineering based on query type

\- Structured output formatting for clarity



\### 🖼️ Image Processing

\- Automatic image extraction from Wikipedia articles

\- Resolution-aware filtering (removes icons and UI elements)

\- Local caching for faster subsequent retrievals



\### 📊 Table Extraction

\- Parses and structures Wikipedia tables

\- JSON storage for flexible querying

\- Interactive table rendering in frontend



\### 💾 Data Management

\- SQLite for metadata and relationships

\- Pinecone for vector embeddings

\- Efficient chunking strategy (400 chars with 30 char overlap)



\### 🔒 Security

\- Environment-based configuration

\- API key protection

\- Input sanitization and validation



---



\## Architecture



```

┌─────────────────────────────────────────────────────────────┐

│                        STREAMLIT UI                         │

│                     (Port 8501)                             │

│  • User Interface  • Query Input  • Response Display        │

└────────────────────────┬────────────────────────────────────┘

&nbsp;                        │ HTTP/REST

&nbsp;                        ↓

┌─────────────────────────────────────────────────────────────┐

│                      FASTAPI BACKEND                        │

│                     (Port 8000)                             │

│  • Request Validation  • RAG Orchestration  • Response      │

│  • Error Handling     • Logging            • API Docs       │

└──────┬──────────────────────┬───────────────────┬──────────┘

&nbsp;      │                      │                   │

&nbsp;      ↓                      ↓                   ↓

┌──────────────┐    ┌──────────────────┐   ┌─────────────┐

│   OPENAI     │    │    PINECONE      │   │   SQLITE    │

│   API        │    │  Vector Store    │   │  Database   │

├──────────────┤    ├──────────────────┤   ├─────────────┤

│ • Embeddings │    │ • 1536-dim       │   │ • Documents │

│ • GPT-4o     │    │ • Similarity     │   │ • Chunks    │

│ • Completion │    │ • Metadata       │   │ • Images    │

└──────────────┘    └──────────────────┘   │ • Tables    │

&nbsp;                                           └─────────────┘

```



\### Tech Stack



| Component | Technology | Purpose |

|-----------|-----------|---------|

| \*\*Backend API\*\* | FastAPI | RESTful API with async support |

| \*\*Frontend UI\*\* | Streamlit | Interactive web interface |

| \*\*LLM\*\* | OpenAI GPT-4o-mini | Answer generation |

| \*\*Embeddings\*\* | OpenAI text-embedding-3-small | Semantic search |

| \*\*Vector DB\*\* | Pinecone | Similarity search at scale |

| \*\*Metadata DB\*\* | SQLite | Structured data storage |

| \*\*Orchestration\*\* | LangChain | LLM workflow management |

| \*\*Web Scraping\*\* | BeautifulSoup4 | Wikipedia content extraction |



---



\## Installation



\### Prerequisites



\- Python 3.11 or higher

\- OpenAI API key (\[Get one here](https://platform.openai.com/api-keys))

\- Pinecone API key (\[Get one here](https://app.pinecone.io))

\- Git



\### Step 1: Clone Repository



```bash

git clone https://github.com/mrityu98/Wikipedia\_Multimodal\_RAG.git

cd Wikipedia\_Multimodal\_RAG

```



\### Step 2: Create Virtual Environment



```bash

\# Windows

python -m venv venv

venv\\Scripts\\activate



\# macOS/Linux

python -m venv venv

source venv/bin/activate

```



\### Step 3: Install Dependencies



```bash

pip install -r requirements.txt

```



\### Step 4: Configure Environment Variables



```bash

\# Copy template

copy .env.example .env



\# Edit .env and add your API keys

notepad .env

```



Required variables:

```env

OPENAI\_API\_KEY=your-openai-key-here

PINECONE\_API\_KEY=your-pinecone-key-here

PINECONE\_INDEX\_NAME=wikipedia-multimodal-rag

PINECONE\_ENVIRONMENT=us-east-1

```



\### Step 5: Initialize Database



```bash

python backend/app/models/database.py

```



\### Step 6: Create Pinecone Index



```python

\# Run this once to create the index

python -c "

from pinecone import Pinecone

import os

from dotenv import load\_dotenv



load\_dotenv()

pc = Pinecone(api\_key=os.getenv('PINECONE\_API\_KEY'))



pc.create\_index(

&nbsp;   name='wikipedia-multimodal-rag',

&nbsp;   dimension=1536,

&nbsp;   metric='cosine'

)

"

```



---



\## Usage



\### 1. Ingest Wikipedia Articles



```bash

\# Ingest a single article

python backend/scripts/ingest\_wikipedia.py "ICC Champions Trophy 2025"



\# Ingest with custom settings

python backend/scripts/ingest\_wikipedia.py "Python programming" \\

&nbsp;   --chunk-size 500 \\

&nbsp;   --chunk-overlap 50 \\

&nbsp;   --no-images

```



This process:

\- Fetches the Wikipedia article

\- Cleans and preprocesses the text

\- Generates embeddings for each chunk

\- Stores vectors in Pinecone

\- Saves metadata, images, and tables to SQLite



\### 2. Start Backend Server



```bash

python backend/main.py

```



The API will be available at:

\- Main API: http://localhost:8000

\- Interactive docs: http://localhost:8000/docs

\- ReDoc: http://localhost:8000/redoc



\### 3. Launch Frontend



```bash

streamlit run frontend/app.py

```



Access the chat interface at http://localhost:8501



\### 4. Ask Questions



Example queries:

\- "Who won the ICC Champions Trophy 2025?"

\- "What are the main features of Python 3.11?"

\- "Tell me about the Taj Mahal's architecture"

\- "Compare India and Pakistan cricket performance"



---



\## API Documentation



\### Core Endpoints



\#### POST `/api/query`

Execute a RAG query and get multimodal response.



\*\*Request:\*\*

```json

{

&nbsp; "query": "Who won ICC Champions Trophy 2025?",

&nbsp; "top\_k": 5,

&nbsp; "include\_images": true,

&nbsp; "include\_tables": true

}

```



\*\*Response:\*\*

```json

{

&nbsp; "query": "Who won ICC Champions Trophy 2025?",

&nbsp; "answer": "India won the ICC Champions Trophy 2025...",

&nbsp; "retrieved\_chunks": \[

&nbsp;   {

&nbsp;     "chunk\_id": 42,

&nbsp;     "document\_title": "ICC Champions Trophy 2025",

&nbsp;     "chunk\_text": "India defeated Pakistan in the final...",

&nbsp;     "similarity\_score": 0.94

&nbsp;   }

&nbsp; ],

&nbsp; "images": \[

&nbsp;   {

&nbsp;     "id": 5,

&nbsp;     "image\_url": "https://...",

&nbsp;     "local\_path": "data/images/doc\_1\_img\_1.jpg",

&nbsp;     "caption": "Trophy presentation ceremony"

&nbsp;   }

&nbsp; ],

&nbsp; "tables": \[

&nbsp;   {

&nbsp;     "id": 2,

&nbsp;     "table\_data": {

&nbsp;       "headers": \["Match", "Team 1", "Team 2", "Winner"],

&nbsp;       "rows": \[\["Final", "India", "Pakistan", "India"]]

&nbsp;     },

&nbsp;     "caption": "Match Results"

&nbsp;   }

&nbsp; ],

&nbsp; "metadata": {

&nbsp;   "latency\_ms": 1234,

&nbsp;   "tokens\_used": 456,

&nbsp;   "sources": \["ICC Champions Trophy 2025"]

&nbsp; }

}

```



\#### GET `/api/health`

Check system health status.



\*\*Response:\*\*

```json

{

&nbsp; "status": "healthy",

&nbsp; "version": "1.0.0",

&nbsp; "database": "connected",

&nbsp; "pinecone": "connected",

&nbsp; "openai": "connected"

}

```



\#### GET `/api/stats`

Get system statistics.



\*\*Response:\*\*

```json

{

&nbsp; "total\_documents": 15,

&nbsp; "total\_chunks": 342,

&nbsp; "total\_images": 28,

&nbsp; "total\_tables": 12,

&nbsp; "llm\_model": "gpt-4o-mini",

&nbsp; "embedding\_model": "text-embedding-3-small"

}

```



For complete API documentation, visit http://localhost:8000/docs after starting the server.



---



\## Configuration



\### Environment Variables



| Variable | Description | Default | Required |

|----------|-------------|---------|----------|

| `OPENAI\_API\_KEY` | OpenAI API key | - | ✅ |

| `PINECONE\_API\_KEY` | Pinecone API key | - | ✅ |

| `PINECONE\_INDEX\_NAME` | Pinecone index name | wikipedia-multimodal-rag | ✅ |

| `PINECONE\_ENVIRONMENT` | Pinecone region | us-east-1 | ✅ |

| `LLM\_MODEL` | OpenAI model for generation | gpt-4o-mini | ❌ |

| `EMBEDDING\_MODEL` | OpenAI embedding model | text-embedding-3-small | ❌ |

| `CHUNK\_SIZE` | Characters per chunk | 400 | ❌ |

| `CHUNK\_OVERLAP` | Overlap between chunks | 30 | ❌ |

| `TOP\_K\_RESULTS` | Number of results to retrieve | 5 | ❌ |

| `MAX\_IMAGES` | Max images per article | 10 | ❌ |

| `MAX\_TABLES` | Max tables per article | 10 | ❌ |



\### Database Schema



The SQLite database uses the following schema:



\- \*\*documents\*\*: Article metadata (title, URL, timestamps)

\- \*\*chunks\*\*: Text segments with embeddings (text, index, vector\_id)

\- \*\*images\*\*: Image metadata (URL, local path, dimensions, caption)

\- \*\*tables\*\*: Structured data (headers, rows, caption)



---



\## Project Structure



```

Wikipedia\_Multimodal\_RAG/

├── backend/

│   ├── app/

│   │   ├── config.py              # Configuration management

│   │   ├── main.py                # FastAPI application

│   │   ├── core/

│   │   │   └── rag\_engine.py      # RAG orchestration logic

│   │   ├── models/

│   │   │   ├── database.py        # SQLAlchemy models

│   │   │   └── schemas.py         # Pydantic schemas

│   │   ├── services/

│   │   │   ├── embedding\_service.py   # OpenAI embeddings

│   │   │   └── vector\_store\_service.py # Pinecone operations

│   │   └── utils/

│   │       ├── text\_processing.py      # Text cleaning \& chunking

│   │       ├── image\_processing.py     # Image extraction

│   │       └── table\_processing.py     # Table parsing

│   └── scripts/

│       └── ingest\_wikipedia.py    # Article ingestion script

├── frontend/

│   └── app.py                     # Streamlit interface

├── data/

│   ├── database/

│   │   └── metadata.db            # SQLite database

│   └── images/                    # Downloaded images

├── docs/

│   └── images/                    # Documentation screenshots

├── .env.example                   # Environment template

├── .gitignore                     # Git ignore rules

├── requirements.txt               # Python dependencies

└── README.md                      # This file

```



---



\## Development



\### Running Tests



```bash

\# Run all tests

pytest



\# Run with coverage

pytest --cov=backend --cov-report=html



\# Run specific test file

pytest tests/test\_rag\_engine.py

```



\### Code Quality



```bash

\# Format code

black backend/ frontend/



\# Lint code

flake8 backend/ frontend/



\# Type checking

mypy backend/

```



\### Adding New Features



1\. Create a feature branch

2\. Implement changes with tests

3\. Update documentation

4\. Submit pull request



---



\## Deployment



\### Docker Deployment



```bash

\# Build images

docker-compose build



\# Start services

docker-compose up -d



\# View logs

docker-compose logs -f

```



\### Cloud Deployment



\#### Railway



1\. Connect GitHub repository

2\. Add environment variables in dashboard

3\. Deploy backend and frontend as separate services

4\. Set start commands:

&nbsp;  - Backend: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`

&nbsp;  - Frontend: `streamlit run frontend/app.py --server.port $PORT`



\#### Render



1\. Create Web Service from repository

2\. Set build command: `pip install -r requirements.txt`

3\. Set start command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`

4\. Add environment variables

5\. Deploy frontend separately with Streamlit start command



---



\## Performance Optimization



\### Indexing Strategy

\- Chunk size optimized for semantic coherence (400 chars)

\- Overlap prevents context loss at boundaries (30 chars)

\- Vector dimension 1536 balances accuracy and speed



\### Caching

\- SQLite results cached for repeated queries

\- Image files stored locally to avoid re-downloading

\- Pinecone query results cached with TTL



\### Scaling Considerations

\- Backend supports horizontal scaling

\- Pinecone handles millions of vectors

\- SQLite suitable for single-server deployments

\- Consider PostgreSQL for multi-server setups



---



\## Troubleshooting



\### Common Issues



\*\*Issue\*\*: `ModuleNotFoundError: No module named 'backend'`

```bash

\# Solution: Add project root to PYTHONPATH

export PYTHONPATH="${PYTHONPATH}:$(pwd)"

```



\*\*Issue\*\*: `pinecone.exceptions.PineconeException: Index not found`

```bash

\# Solution: Create index first

python -c "from pinecone import Pinecone; pc = Pinecone(api\_key='...'); pc.create\_index(...)"

```



\*\*Issue\*\*: Images not displaying in Streamlit

```bash

\# Solution: Check image paths are relative to project root

\# Verify images exist in data/images/ directory

```



\*\*Issue\*\*: Slow query responses

```bash

\# Solutions:

\# 1. Reduce top\_k value (fewer chunks = faster)

\# 2. Use smaller LLM model

\# 3. Enable caching in production

```



---



\## Contributing



Contributions are welcome! Please follow these guidelines:



1\. \*\*Fork the repository\*\*

2\. \*\*Create a feature branch\*\*: `git checkout -b feature/amazing-feature`

3\. \*\*Commit changes\*\*: `git commit -m 'Add amazing feature'`

4\. \*\*Push to branch\*\*: `git push origin feature/amazing-feature`

5\. \*\*Open a Pull Request\*\*



\### Contribution Guidelines



\- Write clear commit messages

\- Add tests for new features

\- Update documentation

\- Follow existing code style

\- Ensure all tests pass



---



\## License



This project is licensed under the MIT License - see the \[LICENSE](LICENSE) file for details.



---



\## Acknowledgments



\- Wikipedia for providing free knowledge

\- OpenAI for powerful language models

\- Pinecone for scalable vector search

\- Streamlit for rapid UI development

\- FastAPI for modern Python web framework



---



\## Contact



\*\*Mrityunjay Kumar Chauhan\*\* - \[@mrityu98](https://github.com/mrityu98)



Project Link: \[https://github.com/mrityu98/Wikipedia\_Multimodal\_RAG](https://github.com/mrityu98/Wikipedia\_Multimodal\_RAG)



---



<div align="center">



\*\*If you found this project helpful, please give it a ⭐!\*\*



Made with ❤️ and Python



</div>

