# Used when we want to keep the OG input or some intermediate data while 
# passing it through the pipeline.

from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

model = ChatMistralAI(model="mistral-small-2506")
parser = StrOutputParser()

code_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a code generator"),
    ("human", "{topic}")
])

explain_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant who explains code in simple terms"),
    ("user", "Explain the following code in simple words:\n{code}")
])

seq = code_prompt | model | parser
seq2 = RunnableParallel(
    {
        "code" : RunnablePassthrough(),
        "explaination": explain_prompt | model | parser
    }
)

chain = seq | seq2
result = chain.invoke({"topic": "Give me the python code for timer"})
print(result['code'])
print(result['explaination'])