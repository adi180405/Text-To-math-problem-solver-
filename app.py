import streamlit as st
from langchain_groq import ChatGroq
from langchain_classic.chains import LLMMathChain,LLMChain
from langchain_core.prompts import PromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import Tool

from langchain_community.callbacks import StreamlitCallbackHandler

## set the streamlit app
st.set_page_config(page_title="Text To math problem solver and data search assistant", page_icon=":robot_face:")
st.title("Text To math problem solver and data search assistant")

grop_api_key=st.sidebar.text_input("Groq API Key", type="password")

if not grop_api_key:
    st.error("Please enter a Groq API Key")
    st.stop()

llm=ChatGroq(api_key=grop_api_key,model="llama-3.1-8b-instant")

## Initialize the tools
wikipedia=WikipediaAPIWrapper()
wikipedia_tool=Tool(
    name="Wikipedia",
    func=wikipedia.run,
    description="A tool for searching the internet to find the various information that provided"
)


# initialize the Math tool
math_chain=LLMMathChain.from_llm(llm=llm)
calculator=Tool(
    name="Calculator",
    func=math_chain.run,
    description="A tools for answering math related Questions. Only input mathematical expression"
)

prompt="""
You are a agent tasked for solving users mathemathical questions. Logical arrives at the solution
and display it point wise
for the question below
Question:{question}
Answer:
"""

prompt_template=PromptTemplate(
    input_variables=["question"],
    template=prompt
)

##combine all the tools into chain

chain=LLMChain(llm=llm,prompt=prompt_template)

reasoning_tool=Tool(
    name="Reasoning",
    func=chain.run,
    description="A tool for answering  and reasoning questions"
)

# initialize the agent

assistant=create_react_agent(
    tools=[wikipedia_tool,calculator,reasoning_tool],
    model=llm
)

if "messages" not in st.session_state:
    st.session_state["messages"]=[
        {"role":"assistant","content":"Hi, I am MathGenAI. How can I help you today?"}

    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

## let's start the interaction
question=st.text_area("Enter you question:")

if st.button("find my answer"):
    if question:
        with st.spinner("Thinking..."):
            st.session_state.messages.append({"role":"user","content":question})
            st.chat_message("user").write(question)
            
            st_cb=StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)
            response = assistant.invoke(
                {"messages": st.session_state.messages},
                config={"callbacks": [st_cb]}
            )

            st.session_state.messages.append({"role":"assistant","content":response})
            st.write("### Response")
            st.success(response)

    else:
        st.error("Please enter a question")