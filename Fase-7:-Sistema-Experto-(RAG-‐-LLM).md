# Fase 7: Sistema Experto de Reglas (RAG - LLM)

Esta fase implementa un componente de **Inteligencia Aumentada (IA Generativa)**. Su objetivo es crear un "Experto de IA" capaz de responder preguntas en lenguaje natural sobre las reglas del billar Bola 9 y la documentación técnica del proyecto.

Esto se logra mediante la arquitectura **RAG (Retrieval-Augmented Generation)**, que alimenta un Modelo de Lenguaje Grande (LLM) con el conocimiento específico del proyecto, mitigando el problema de las "alucinaciones" y permitiendo respuestas precisas y basadas en hechos.

---

## `crear_vectorstore.py` (Paso 1: Adquisición de Conocimiento)

* **Propósito:** Este módulo es el componente de **Adquisición de Conocimiento**. Su función es implementar el *pipeline* ETL (Extract, Transform, Load) para construir la base de datos de conocimiento del proyecto.
* **Funcionamiento (Pipeline RAG Builder):**
    1.  **Carga (Extract):** Utiliza *Document Loaders* (ej., `PyPDFLoader`) para leer el corpus de documentación (reglas del juego, especificaciones técnicas).
    2.  **Chunking (División):** Emplea `RecursiveCharacterTextSplitter` para dividir los documentos en fragmentos (*chunks*) de tamaño manejable (ej., 1000 caracteres), asegurando que el contexto semántico se mantenga.
    3.  **Embedding (Transform):** Los fragmentos de texto se transforman en vectores numéricos (`embeddings`) de alta dimensión.
    4.  **Persistencia (Load):** Los vectores se indexan y almacenan en una **Vector Store** persistente (ej., ChromaDB), listos para la consulta semántica.
* **Código Clave:**
    ```python
    vectordb = Chroma.from_documents(
        documents=texts,
        embedding=embeddings,
        persist_directory=db_path
    )
    ```

## `actualizar_vectorstore.py` (Paso 2: Mantenimiento)

* **Propósito:** Módulo de **mantenimiento** del sistema RAG. Permite la **actualización incremental** de la Vector Store sin el alto coste de regenerar toda la base de datos desde cero.
* **Funcionamiento:**
    1.  **Conexión:** Se conecta al índice vectorial ya existente (`Chroma(persist_directory=...)`).
    2.  **Procesamiento:** Procesa solo los documentos *nuevos* o *modificados*.
    3.  **Indexación Incremental:** Utiliza `vectordb.add_documents()` para **adjuntar** los nuevos *embeddings* al índice, asegurando que el experto siempre tenga la información más reciente.
* **Código Clave:**
    ```python
    vectordb = Chroma(persist_directory=db_path, embedding_function=embeddings)
    vectordb.add_documents(texts)
    vectordb.persist()
    ```

## `preguntar_experto.py` (Paso 3: Consulta Básica RAG)

* **Propósito:** Prueba funcional del *pipeline* RAG (sin estado). Demuestra cómo el conocimiento del proyecto se utiliza para aumentar la capacidad de respuesta del LLM.
* **Funcionamiento (Flujo RAG Básico):**
    1.  **Recuperación:** El `retriever` toma la pregunta del usuario y busca los **K fragmentos de texto** más semánticamente similares en la Vector Store.
    2.  **Aumento:** Los fragmentos recuperados se inyectan en el *prompt* del LLM.
    3.  **Generación:** El LLM (`OpenAI`) genera una respuesta factual basada en la documentación proporcionada.
* **Código Clave:**
    ```python
    qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever)
    ```

## `preguntar_experto_memoria.py` (Paso 4: Agente Conversacional)

* **Propósito:** Es la implementación más avanzada del sistema RAG. Implementa un **agente conversacional con memoria (stateful)**, capaz de entender el contexto y responder a preguntas de seguimiento.
* **Funcionamiento (RAG con Estado):**
    1.  **Memoria de Búfer:** Utiliza `ConversationBufferMemory` de LangChain para almacenar el historial de `pregunta-respuesta` de la sesión.
    2.  **Cadena Conversacional:** Emplea `ConversationalRetrievalChain`. Esta cadena especializada utiliza el LLM para "re-frasear" la pregunta actual (ej., "*¿Y qué pasa si fallo?*") usando el historial, creando una pregunta independiente y completa antes de consultar al *retriever*.
* **Código Clave:**
    ```python
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory
    )
    ```

## `preguntar_experto_API.py` (Paso 5: Despliegue)

* **Propósito:** Traslada el sistema de IA Generativa a un **servicio de *back-end***, exponiendo la lógica del motor RAG a través de una API REST (Flask).
* **Funcionamiento:**
    1.  **Carga Única Global:** La Vector Store y la cadena RAG (`RetrievalQA`) se inicializan **una sola vez** al arrancar el servidor Flask, optimizando el rendimiento.
    2.  **Endpoint POST:** Define un *endpoint* (`/api/query_expert`) que acepta solicitudes `POST` con la pregunta del usuario en formato JSON.
    3.  **Servicio Desacoplado:** El modelo RAG se convierte en un microservicio que devuelve la respuesta en JSON, permitiendo que la aplicación web final lo consuma.
* **Código Clave:**
    ```python
    @app.route('/api/query_expert', methods=['POST'])
    def query_expert_api():
        # ... (Procesamiento de la query)
        return jsonify({ "answer": answer })
    ```