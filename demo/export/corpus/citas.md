# Respuestas con citas

Una respuesta con citas indica qué fragmento respalda cada afirmación. El lector puede comprobarla y el sistema puede verificarla.

## Formato

Lo habitual es numerar los fragmentos del contexto y pedir al modelo que cite con corchetes, como [1] o [2].

## Verificación

Un verificador revisa cada oración citada contra su fragmento. Una versión simple mide cuántas palabras de contenido de la oración aparecen en el fragmento. Una versión más estricta usa un juez LLM.

## Cuando no hay respuesta

Si el contexto no contiene la respuesta, el modelo debe decirlo y no citar nada. Inventar una cita es peor que no responder.
