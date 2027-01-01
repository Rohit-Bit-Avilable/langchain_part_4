from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel # to excute parllel chain 
from dotenv import load_dotenv

load_dotenv()

llm1 = ChatGoogleGenerativeAI(model = "gemini-3.5-flash-lite")

llm2 = ChatGroq(model = "openai/gpt-oss-20b")

prompt_1 = PromptTemplate(
    template = 'Give the proper note of \n {text}',
    input_variables=['text']
) 

prompt_2 = PromptTemplate(
    template='Give the  10 quize of topic {text}',
    input_variables=['text']
)

prompt_3 = PromptTemplate(
    template='Merge the notes ->{notes} and quiz ->{quiz} in single doccuments ',
    input_variables=['notes','quiz']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    "notes":prompt_1|llm1|parser,
    "quiz":prompt_2|llm2|parser
})

mergechain = prompt_3|llm1|parser

chain = parallel_chain|mergechain
text ="""Deep Learning is a subfield of Artificial Intelligence (AI) and Machine Learning (ML).
It is inspired by the structure and working process of the human brain.
Deep Learning uses artificial neural networks to learn from large amounts of data.
These networks contain multiple layers of interconnected artificial neurons.
Each layer processes information and passes the results to the next layer.
Deep Learning automatically identifies important patterns and features from data.
Unlike traditional machine learning, it requires less manual feature extraction.
It can work with different types of data, such as images, text, audio, and video.
Deep Learning is widely used in modern intelligent applications and systems.
Examples include facial recognition, self-driving cars, chatbots, and voice assistants.Deep Learning works by processing input data through multiple layers of a neural network.
First, the input data is provided to the input layer of the network.
The input layer receives information such as images, numbers, or text.
After that, the hidden layers process the information using mathematical operations.
Each neuron applies weights, biases, and an activation function to its input.
Weights determine the importance of different input features during processing.
The activation function introduces non-linearity into the neural network.
The final layer produces an output based on the learned information.
During training, the network compares its prediction with the actual answer.
It updates its weights and biases to reduce prediction errors.
Training is the process of teaching a neural network to make accurate predictions.
Initially, the network receives training data and produces an output.
The predicted output is compared with the actual output using a loss function.
The loss function measures how much error exists in the prediction.
Backpropagation calculates how each weight contributes to the prediction error.
An optimization algorithm such as Gradient Descent updates the weights and biases.
This process is repeated over multiple iterations to improve model performance.
One complete pass through the training dataset is called an epoch.
After training, the model is evaluated using unseen testing data.
A well-trained model should perform accurately on new and unseen information.
"""

result = chain.invoke({"text":text})

print(result)

chain.get_graph().print_ascii()