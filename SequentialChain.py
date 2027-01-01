from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
# pip install grandalf  -> for visualization of pipline flow

load_dotenv()


llm = ChatGroq(model = "openai/gpt-oss-20b")

template1 = PromptTemplate(
    template="Give the details reports {topic}",
    input_variables=['topic']
)

template2 = PromptTemplate(
    template = "Summarize the report in 10 lines {text}",
    input_variables=['text']
)

parser = StrOutputParser()

chain = template1 | llm | parser |template2| llm |parser

result = chain.invoke({'topic':'DeepLearning'})

print (result)

chain.get_graph().print_ascii()# viaualization of pipline flow 

