from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv()


llm = ChatGroq(model = "openai/gpt-oss-20b")

template = PromptTemplate(
    template = "Give the 5 interseting fact {topic}",
    input_variables=['topic']
)

parser = StrOutputParser()


chain = template | llm | parser

result = chain.invoke({'topic':"World"})

print(result)