"""OE2: deteccion y segmentacion de lesiones tipo masa.

Todavia vacio. Las lineas base previstas son MassSeg-Framework (YOLOv11 mas
contornos activos de Chan-Vese) y el transformador de deteccion deformable, y
sobre ellas se construye el metodo propio.

Mientras esta parte no exista, los experimentos de OE3 trabajan sobre las
mascaras anotadas de la base de datos. Eso es deliberado: aisla la pregunta de
la tesis, que es cuanta informacion conserva cada representacion, del error que
introduciria un detector todavia sin ajustar.
"""
