import os
from mistralai.client import Mistral #client para versiones >2.0.0
# Configuración del cliente de Mistral
# 1º método
# api_key = os.getenv("MISTRAL_API_KEY", "<<AQUI TU API KEY>>")
# 2º método
from dotenv import load_dotenv
load_dotenv()  # Carga las variables del archivo .env en os.environ
api_key = os.getenv("MISTRAL_API_KEY")

#Seleccionar modelo
model = "ministral-8b-2512"

client = Mistral(api_key=api_key)

def LLM_response(caracteristicas):
    """
    Genera un anuncio inmobiliario utilizando Mistral AI.

    Args:
        caracteristicas (str): Características del inmueble.

    Returns:
        str: Anuncio generado por el modelo o mensaje de error.
    """

    prompt_template = f"""Eres un agente inmobiliario profesional.

    Tu tarea es generar un anuncio inmobiliario atractivo
    a partir de las características proporcionadas.

    Características del inmueble: {caracteristicas}

    Instrucciones:
    - Genera un título atractivo.
    - Redacta una descripción clara y profesional.
    - Destaca las principales características.
    - No inventes información.

    Genera el anuncio:"""

    try:
        # Realizar la llamada a la API de Mistral
        chat_response = client.chat.complete(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt_template,
                },
            ]
        )
        
        # Extraer y devolver la respuesta
        return chat_response.choices[0].message.content
        
    except Exception as e:
        return f"Lo siento, ha ocurrido un error al generar la receta: {str(e)}. Por favor, inténtelo de nuevo."

# Comentar cuando ya tengamos la aplicación hecha para evitar redundancia
'''if __name__=="__main__":
    print(">>>>>>>>> Prueba con características válidas:")
    test_caracteristicas = "Piso en Canals, 112 m², 4 habitaciones, 2 baños, balcón, aire acondicionado, orientación este, 95.000 €"
    anuncio = LLM_response(test_caracteristicas)
    print(anuncio)

    print(">>>>>>>>> Prueba sin características:")
    test_sin_caracteristicas = "hola que tal"
    anuncio2 = LLM_response(test_sin_caracteristicas)
    print(anuncio2)
'''