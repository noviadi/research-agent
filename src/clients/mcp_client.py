import os
import asyncio
import gradio as gr
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import tools_condition, ToolNode
from typing import Annotated, List
from typing_extensions import TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Import the MultiServerMCPClient
from langchain_mcp_adapters.client import MultiServerMCPClient

from dotenv import load_dotenv
load_dotenv()

GOOGLE_GEMINI_API_KEY = os.getenv("GOOGLE_GEMINI_API_KEY")

# --- Multi-server configuration dictionary ---
# This dictionary defines all the servers the client will connect to
server_configs = {
    "vision": {
        "command": "uv",
        "args": ["run", "-m", "src.servers.visual_analysis_server"], 
        "transport": "stdio",
    },
    "wikipedia": {
        "command": "uv",
        "args": ["run", "-m", "src.servers.wikipedia_server"], 
        "transport": "stdio",
    }
}

# LangGraph state definition (remains the same)
class State(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]


# --- 'create_graph' now accepts the list of tools directly ---
def create_graph(tools: list):
    # LLM configuration (remains the same)
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0, google_api_key=GOOGLE_GEMINI_API_KEY )
    llm_with_tools = llm.bind_tools(tools)

    # --- Updated system prompt to reflect new capabilities ---
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", "You are an expert research assistant. Your purpose is to provide comprehensive answers to user requests. "
               "You have access to a specialized set of tools for analyzing the content of images and another set for researching topics on Wikipedia. "
               "Intelligently chain these tools together to fulfill the user's request. For example, if a user asks about an image, first analyze the image to understand what it is, then use that understanding to perform research."),        
        MessagesPlaceholder("messages")
    ])

    chat_llm = prompt_template | llm_with_tools

    # Define chat node (remains the same)
    def chat_node(state: State) -> State:
        response = chat_llm.invoke({"messages": state["messages"]})
        return {"messages": [response]}

    # Build LangGraph with tool routing (remains the same)
    graph = StateGraph(State)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tool_node", ToolNode(tools=tools))
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition, {
        "tools": "tool_node",
        "__end__": END
    })
    graph.add_edge("tool_node", "chat_node")

    return graph.compile(checkpointer=MemorySaver())


# --- Main function now uses MultiServerMCPClient ---
async def main():
    # As per the error message, instantiate the client directly
    # The client will manage the server subprocesses internally
    client = MultiServerMCPClient(server_configs)
    
    # Get a single, unified list of tools from all connected servers
    all_tools = await client.get_tools()

    # Create the LangGraph agent with the aggregated list of tools
    agent = create_graph(all_tools)
    
    print("The research assistant is ready on a web interface.")

    with gr.Blocks() as demo:
        gr.Markdown("# Research Assistant")
        chatbot = gr.Chatbot(label="Chat", height=500)

        with gr.Row():
            image_box = gr.Image(type="filepath", label="Image")

            text_box = gr.Textbox(
                label="Ask a question about the image or text", scale=2
            )
        
        submit_button = gr.Button("Submit")


        async def get_agent_response(user_text, image_path, chat_history):
            if image_path:
                full_message = f"{user_text}\n\nImage: {image_path}"
                chat_history.append(((image_path,), None))
                chat_history.append((user_text, None))
            else:
                full_message = user_text
                chat_history.append((user_text, None))
            

            response = await agent.ainvoke(
                {"messages": [("user", full_message)]},
                config={"configurable": {"thread_id": "multi-server-session"}}
            )

            bot_message = response["messages"][-1].content
            chat_history.append((None, bot_message))

            return "", chat_history, None
        

        submit_button.click(
            get_agent_response,
            inputs=[text_box, image_box, chatbot],
            outputs=[text_box, chatbot, image_box]
        )
    
    demo.launch()


if __name__ == "__main__":
    asyncio.run(main())