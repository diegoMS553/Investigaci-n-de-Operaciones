import numpy as np

def metodo_costo_minimo_mejorado(oferta, demanda, costos):
    """
    Implementa el método de costo mínimo con manejo de empates
    """
    # Convertir a arrays numpy
    oferta = np.array(oferta)
    demanda = np.array(demanda)
    costos = np.array(costos)
    
    # Verificar y balancear el problema
    total_oferta = np.sum(oferta)
    total_demanda = np.sum(demanda)
    
    print(f"Oferta total: {total_oferta}, Demanda total: {total_demanda}")
    
    if total_oferta != total_demanda:
        print("El problema no está balanceado. Agregando origen/destino ficticio...")
        if total_oferta > total_demanda:
            # Agregar columna de demanda ficticia
            demanda = np.append(demanda, total_oferta - total_demanda)
            costos = np.column_stack([costos, np.zeros(len(oferta))])
        else:
            # Agregar fila de oferta ficticia
            oferta = np.append(oferta, total_demanda - total_oferta)
            costos = np.row_stack([costos, np.zeros(len(demanda))])
    
    oferta_rest = oferta.copy()
    demanda_rest = demanda.copy()
    asignacion = np.zeros_like(costos, dtype=int)
    
    print(f"Oferta: {oferta}")
    print(f"Demanda: {demanda}")
    print("Matriz de costos:")
    print(costos)
    print()
    
    iteracion = 0
    while np.sum(oferta_rest) > 0:
        iteracion += 1
        # Encontrar todas las celdas con costo mínimo
        min_val = float('inf')
        celdas_minimas = []
        
        for i in range(len(oferta)):
            for j in range(len(demanda)):
                if oferta_rest[i] > 0 and demanda_rest[j] > 0:
                    if costos[i][j] < min_val:
                        min_val = costos[i][j]
                        celdas_minimas = [(i, j)]
                    elif costos[i][j] == min_val:
                        celdas_minimas.append((i, j))
        
        if not celdas_minimas:
            break
        
        # Si hay empate, elegir la celda con mayor demanda
        if len(celdas_minimas) > 1:
            # Ordenar por demanda descendente
            celdas_minimas.sort(key=lambda x: demanda_rest[x[1]], reverse=True)
        
        i_min, j_min = celdas_minimas[0]
        
        # Asignar cantidad máxima posible
        cantidad = min(oferta_rest[i_min], demanda_rest[j_min])
        asignacion[i_min][j_min] = cantidad
        oferta_rest[i_min] -= cantidad
        demanda_rest[j_min] -= cantidad
        
        print(f"Iteración {iteracion}: Asignar {cantidad} en ({i_min},{j_min}) - Costo: {costos[i_min][j_min]}")
        print(f"Oferta restante: {oferta_rest}, Demanda restante: {demanda_rest}")
    
    costo_total = np.sum(asignacion * costos)
    
    print(f"\nMatriz de asignación final:")
    print(asignacion)
    print(f"Costo total: {costo_total}")
    
    return asignacion, costo_total

# Tu ejemplo
oferta = np.array([70, 385])
demanda = np.array([100, 350, 251, 61])
costos = np.array([
    [55, 100, 17, 25],
    [25, 15, 19, 61]
])

print("=== RESOLVIENDO TU PROBLEMA ===")
resultado, costo_total = metodo_costo_minimo_mejorado(oferta, demanda, costos)

""" oferta = np.array([100,100,100])
demanda = np.array([100,50,150])
costos = np.array([
    [5,7,16],
    [10,30,21],
    [20,15,60]
]) """


""" oferta = np.array([100,100,100])
demanda = np.array([100,50,150])
costos = np.array([
    [5,7,16],
    [10,30,21],
    [20,15,60]
]) """


