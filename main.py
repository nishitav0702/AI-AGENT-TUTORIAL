from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser  

from langchain_classic.agents import create_tool_calling_agent, AgentExecutor #to execute agent

from tools import search_tool, wiki_tool, save_tool

load_dotenv()  # Load environment variables from .env file


#setting up a prompt template 
class ResearchResponse(BaseModel): #inherit from BaseModel to define the structure of the output
    topic: str
    summary: str
    sources: list[str]
    tools: list[str]


#set up an LLM
# llm = ChatOpenAI(model_name="gpt-4o-mini")
# llm2 = ChatAnthropic(model_name="claude-3-5-sonnet-20241022")
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

#test to see if it works
# response = llm.invoke("What is the meaning of life?")
# print(response)

parser = PydanticOutputParser(pydantic_object=ResearchResponse)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system", #we can find this on langachain agent documentation
            """
            You are a research assistant that will help generate a reseach paper.
            Answer the user query and use the necessary tools.
            Wrap the output in this format and provide no other text
            Format your research output so that it is easy to read.
            Follow these rules:
            - Use a clear title.
            - Divide the research into relevant headings and subheadings.
            - Use bullet points and numbered lists wherever appropriate.
            - Keep paragraphs short.
            - Add blank lines between sections.
            - Include a conclusion at the end.
            - Avoid presenting the entire response as one long paragraph.\n{format_instructions}
            """,
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query} "),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions()) 
# .partial converts our researchresponse class to a stringa n gives it to the prompt
#template so that the LLM knows what format to output in

tools=[search_tool, wiki_tool, save_tool] #list of tools we want to use in our agent

agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=tools
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True #to see though process
)

query=input("What can I help you research? ") #take input from user

raw_response = agent_executor.invoke({"query": query}) 
# we can add muliple prompt variables such as 
#, "name": "Henri" just add name with query in human parameter
print(raw_response)  
try:
    structured_response = parser.parse(raw_response.get("output")[0]["text"])
 # This will print the structured output as a ResearchResponse object
except Exception as e:
    print("Error parsing response:", e, 'Raw response:", raw_response)')

