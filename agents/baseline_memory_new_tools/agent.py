"""
Агент DataAnalyst по корпоративной БД с памятью и поиском по документам.

Реализует работу с инструментами:
- search_tables: Поиск таблиц в LanceDB
- execute_sql: Выполнение SQL запросов
- save_note/list_notes/read_notes: Работа с памятью
- save_findings: Сохранение находок
- search_best_practices/search_meeting_summaries/search_strategic_documents/
  fetch_relevant_chunks: Поиск по неструктурированным документам
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional, Tuple

import openai

from agents.baseline_memory_new_tools.config import (
    BASE_URL_LLM,
    API_KEY,
    MODEL,
    get_system_prompt,
    TOOLS_DESCRIPTION,
    SEARCH_LIMITS,
    MAX_TOKENS,
    TEMPERATURE,
    PARALLEL_TOOL_CALLS,
    MAX_PARALLEL_WORKERS
)
from agents.baseline_memory_new_tools.tools import (
    SearchTablesTool,
    ExecuteSQLTool,
    SaveNoteTool,
    ListNotesTool,
    ReadNotesTool,
    SaveFindingsTool,
    MemoryStore,
    create_tools,
    get_tools_schema
)
from agents.schema.output_schema import (
    DataAnalystOutput,
    TokenCounts,
    SourceItem,
    HistoryItem
)


class DataAnalystAgent:
    """
    Агент для поиска и анализа данных в корпоративной БД с памятью и поиском по документам.
    """

    def __init__(
        self,
        base_url: str = BASE_URL_LLM,
        api_key: str = API_KEY,
        model: str = MODEL,
        search_limits: int = SEARCH_LIMITS,
        parallel_tool_calls: bool = PARALLEL_TOOL_CALLS,
        max_parallel_workers: int = MAX_PARALLEL_WORKERS
    ):
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.search_limits = search_limits
        self.parallel_tool_calls = parallel_tool_calls
        self.max_parallel_workers = max_parallel_workers

        self.client = openai.Client(base_url=base_url, api_key=api_key)

        # Создаём инструменты
        (
            self.search_tool,
            self.sql_tool,
            self.save_note_tool,
            self.list_notes_tool,
            self.read_notes_tool,
            self.save_findings_tool,
            self.memory_store,
            self.best_practices_tool,
            self.meeting_summaries_tool,
            self.strategic_documents_tool,
            self.relevant_chunks_tool,
        ) = create_tools()

        self._messages: List[Dict[str, str]] = []
        self._tool_call_count = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0

        self._init_system_prompt()

    def _init_system_prompt(self) -> None:
        system_content = f"{get_system_prompt()}\n\n{TOOLS_DESCRIPTION}"
        self._messages = [{"role": "system", "content": system_content}]

    def reset(self) -> None:
        self._init_system_prompt()
        self._tool_call_count = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self.memory_store.clear()

    def run(self, user_query: str) -> DataAnalystOutput:
        start_time = time.time()

        self._messages.append({"role": "user", "content": user_query})

        final_answer = None
        tool_results_info: List[List[SourceItem]] = []

        while self._tool_call_count < self.search_limits:
            response = self._call_llm()

            if hasattr(response, 'usage') and response.usage:
                self._total_input_tokens += response.usage.prompt_tokens
                self._total_output_tokens += response.usage.completion_tokens

            message = response.choices[0].message

            self._messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": message.tool_calls if hasattr(message, 'tool_calls') else None
            })

            if hasattr(message, 'tool_calls') and message.tool_calls:
                tool_results = self._execute_tool_calls_batch(
                    message.tool_calls,
                    parallel=self.parallel_tool_calls,
                    max_workers=self.max_parallel_workers
                )

                for tool_call_id, (observation, sources, tool_name, tool_args) in tool_results.items():
                    if sources:
                        tool_results_info.append(sources)

                    self._messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": observation,
                        "tool_name": tool_name,
                        "tool_args": tool_args
                    })
                continue

            content = message.content or ""
            if content:
                final_answer = content
                break

        if final_answer is None:
            final_answer = "Достигнут лимит вызовов инструментов. Ответ может быть неполным."

        end_time = time.time()

        return DataAnalystOutput(
            message=final_answer,
            history=self._get_history(),
            sources=tool_results_info,
            token_counts=TokenCounts(
                input_tokens=self._total_input_tokens,
                output_tokens=self._total_output_tokens
            ),
            latency=end_time - start_time
        )

    def _call_llm(self) -> Any:
        messages = []
        for msg in self._messages:
            msg_copy = {"role": msg["role"]}
            if "content" in msg and msg["content"]:
                msg_copy["content"] = msg["content"]
            if msg["role"] == "tool":
                msg_copy["tool_call_id"] = msg.get("tool_call_id", "")
            if msg["role"] == "assistant" and "tool_calls" in msg and msg["tool_calls"]:
                msg_copy["tool_calls"] = msg["tool_calls"]
            messages.append(msg_copy)

        tools_schema = get_tools_schema()

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools_schema,
            tool_choice="auto",
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE
        )

        return response

    def _execute_tool_call(self, tool_call) -> Tuple[str, List[SourceItem], str, Dict]:
        function_name = tool_call.function.name

        try:
            arguments = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError:
            return "Ошибка: Некорректный формат аргументов", [], "unknown", {}

        sources: List[SourceItem] = []

        if function_name == "search_tables":
            query = arguments.get("query", "")
            k = arguments.get("k", 5)
            vector_weight = arguments.get("vector_weight", 0.7)

            result, tables = self.search_tool.run(
                query=query, k=k, vector_weight=vector_weight
            )
            return result, sources, function_name, arguments

        elif function_name == "execute_sql":
            query = arguments.get("query", "")
            result, _ = self.sql_tool.run(query=query)

            for table_name in self.sql_tool.get_queried_tables():
                sources.append(SourceItem(table_name=table_name))

            return result, sources, function_name, arguments

        elif function_name == "save_note":
            key = arguments.get("key", "")
            content = arguments.get("content", "")
            result = self.save_note_tool.run(key=key, content=content)
            return result, sources, function_name, arguments

        elif function_name == "list_notes":
            result = self.list_notes_tool.run()
            return result, sources, function_name, arguments

        elif function_name == "read_notes":
            key = arguments.get("key", None)
            result = self.read_notes_tool.run(key=key)
            return result, sources, function_name, arguments

        elif function_name == "save_findings":
            question = arguments.get("question", "")
            answer = arguments.get("answer", "")
            evidence = arguments.get("evidence", "")
            result = self.save_findings_tool.run(
                question=question, answer=answer, evidence=evidence
            )
            return result, sources, function_name, arguments

        elif function_name == "search_best_practices":
            result, doc_sources = self.best_practices_tool.run(
                query=arguments.get("query", ""),
                top_k=arguments.get("top_k", 10),
                folder=arguments.get("folder"),
                source_document=arguments.get("source_document"),
            )
            sources.extend(self._make_doc_sources(doc_sources))
            return result, sources, function_name, arguments

        elif function_name == "search_meeting_summaries":
            result, doc_sources = self.meeting_summaries_tool.run(
                query=arguments.get("query", ""),
                top_k=arguments.get("top_k", 10),
                event_type=arguments.get("event_type"),
                date_from=arguments.get("date_from"),
                date_to=arguments.get("date_to"),
            )
            sources.extend(self._make_doc_sources(doc_sources))
            return result, sources, function_name, arguments

        elif function_name == "search_strategic_documents":
            result, doc_sources = self.strategic_documents_tool.run(
                query=arguments.get("query", ""),
                top_k_docs=arguments.get("top_k_docs", 5),
                event_type=arguments.get("event_type"),
                date_from=arguments.get("date_from"),
                date_to=arguments.get("date_to"),
            )
            sources.extend(self._make_doc_sources(doc_sources))
            return result, sources, function_name, arguments

        elif function_name == "fetch_relevant_chunks":
            result, doc_sources = self.relevant_chunks_tool.run(
                entity_title=arguments.get("entity_title", ""),
                query=arguments.get("query", ""),
                top_k=arguments.get("top_k", 5),
            )
            sources.extend(self._make_doc_sources(doc_sources))
            return result, sources, function_name, arguments

        else:
            return f"Ошибка: Неизвестный инструмент {function_name}", [], "unknown", {}

    @staticmethod
    def _make_doc_sources(doc_sources: List[Dict[str, Any]]) -> List[SourceItem]:
        """
        Преобразовать источники-документы неструктурированных индексов в
        SourceItem. Метка документа кладётся в table_name в формате
        "<index>:<document>" (отдельных полей под документы в схеме нет).
        """
        items: List[SourceItem] = []
        for src in doc_sources:
            index = src.get("index", "")
            document = src.get("document", "")
            label = f"{index}:{document}" if index else str(document)
            items.append(SourceItem(table_name=label))
        return items

    def _execute_tool_calls_batch(
        self,
        tool_calls,
        parallel: bool = True,
        max_workers: int = 4
    ) -> Dict[str, Tuple[str, List[SourceItem], str, Dict]]:
        results: Dict[str, Tuple[str, List[SourceItem], str, Dict]] = {}

        if len(tool_calls) == 1:
            tool_call = tool_calls[0]
            self._tool_call_count += 1
            result = self._execute_tool_call(tool_call)
            results[tool_call.id] = result
            return results

        if parallel and len(tool_calls) > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_call = {
                    executor.submit(self._execute_tool_call, tc): tc
                    for tc in tool_calls
                }

                for future in as_completed(future_to_call):
                    tool_call = future_to_call[future]
                    try:
                        result = future.result()
                        results[tool_call.id] = result
                        self._tool_call_count += 1
                    except Exception as e:
                        results[tool_call.id] = (
                            f"Ошибка при выполнении инструмента: {str(e)}",
                            [],
                            tool_call.function.name,
                            {}
                        )
                        self._tool_call_count += 1
        else:
            for tool_call in tool_calls:
                self._tool_call_count += 1
                result = self._execute_tool_call(tool_call)
                results[tool_call.id] = result

        return results

    def _get_history(self) -> List[HistoryItem]:
        history = []

        for msg in self._messages:
            role = msg["role"]
            content = msg.get("content", "")

            if role == "system":
                continue

            if role == "tool":
                tool_name = msg.get("tool_name", "")
                tool_args = msg.get("tool_args", {})

                if tool_name:
                    history.append(HistoryItem(
                        role="tool",
                        content="",
                        tool_name=tool_name,
                        tool_args=tool_args,
                        tool_result=content
                    ))
            elif role == "assistant":
                tool_calls = msg.get("tool_calls")

                if tool_calls:
                    tool_names = []
                    tool_args_list = []
                    for tc in tool_calls:
                        tool_names.append(tc.function.name)
                        try:
                            tool_args_list.append(json.loads(tc.function.arguments))
                        except json.JSONDecodeError:
                            tool_args_list.append({})

                    history.append(HistoryItem(
                        role=role,
                        content=content,
                        tool_names=tool_names,
                        tool_args_list=tool_args_list
                    ))
                elif content:
                    history.append(HistoryItem(role=role, content=content))
            else:
                history.append(HistoryItem(role=role, content=content))

        return history

    def get_token_usage(self) -> TokenCounts:
        return TokenCounts(
            input_tokens=self._total_input_tokens,
            output_tokens=self._total_output_tokens
        )

    def get_tool_call_count(self) -> int:
        return self._tool_call_count

    def get_notes(self) -> Dict[str, str]:
        """Получение всех заметок из памяти."""
        return self.memory_store.get_notes()

    def get_findings(self):
        """Получение всех находок из памяти."""
        return self.memory_store.get_findings()

    def read_all_findings(self) -> str:
        """Чтение всех находок в форматированном виде."""
        return self.memory_store.read_findings()


def create_agent() -> DataAnalystAgent:
    return DataAnalystAgent()


def run_single_query(query: str, agent: Optional[DataAnalystAgent] = None) -> DataAnalystOutput:
    if agent is None:
        agent = DataAnalystAgent()
    return agent.run(query)
