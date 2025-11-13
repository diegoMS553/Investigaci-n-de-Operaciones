import math
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
import copy

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, AutoMinorLocator, FormatStrFormatter


# ==========================
#   Programación Lineal
#   Método Gráfico (2 vars) y Simplex (n vars)
# ==========================


TOL = 1e-9


@dataclass
class Constraint:
    coefficients: List[float]  # coeficientes de las variables
    sense: str  # one of: "<=", ">=", "="
    rhs: float  # lado derecho

    def satisfied_by(self, point: List[float]) -> bool:
        value = sum(a * x for a, x in zip(self.coefficients, point))
        if self.sense == "<=":
            return value <= self.rhs + TOL
        if self.sense == ">=":
            return value >= self.rhs - TOL
        # sense == "="
        return abs(value - self.rhs) <= 1e-7


@dataclass
class Objective:
    kind: str  # "max" or "min"
    coefficients: List[float]  # coeficientes de la función objetivo

    def evaluate(self, point: List[float]) -> float:
        return sum(c * x for c, x in zip(self.coefficients, point))


# ==========================
#   MÉTODO GRÁFICO (2 variables)
# ==========================

def solve_intersection_2d(c1: Constraint, c2: Constraint) -> Optional[Tuple[float, float]]:
    """Resuelve intersección entre dos restricciones para 2 variables"""
    if len(c1.coefficients) != 2 or len(c2.coefficients) != 2:
        return None
    a1, b1 = c1.coefficients
    a2, b2 = c2.coefficients
    det = a1 * b2 - a2 * b1
    if abs(det) < TOL:
        return None
    x = (c1.rhs * b2 - c2.rhs * b1) / det
    y = (a1 * c2.rhs - a2 * c1.rhs) / det
    return (x, y)


def enumerate_vertices_2d(constraints: List[Constraint]) -> List[Tuple[float, float]]:
    """Encuentra vértices factibles para 2 variables"""
    vertices: List[Tuple[float, float]] = []
    n = len(constraints)
    for i in range(n):
        for j in range(i + 1, n):
            point = solve_intersection_2d(constraints[i], constraints[j])
            if point is None:
                continue
            x, y = point
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            if is_feasible_2d(point, constraints):
                vertices.append(point)

    # Eliminar duplicados por tolerancia
    unique: List[Tuple[float, float]] = []
    for x, y in vertices:
        if not any((abs(x - ux) <= 1e-7 and abs(y - uy) <= 1e-7) for ux, uy in unique):
            unique.append((x, y))
    return unique


def is_feasible_2d(point: Tuple[float, float], constraints: List[Constraint]) -> bool:
    x, y = point
    for c in constraints:
        if not c.satisfied_by([x, y]):
            return False
    return True


def order_polygon(points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not points:
        return []
    centroid_x = sum(p[0] for p in points) / len(points)
    centroid_y = sum(p[1] for p in points) / len(points)
    def angle(p: Tuple[float, float]) -> float:
        return math.atan2(p[1] - centroid_y, p[0] - centroid_x)
    return sorted(points, key=angle)


def optimize_on_vertices_2d(obj: Objective, vertices: List[Tuple[float, float]]):
    """Optimiza en vértices para 2 variables"""
    if not vertices:
        return None
    best_point = None
    best_value = None
    for x, y in vertices:
        val = obj.evaluate([x, y])
        if best_point is None:
            best_point = (x, y)
            best_value = val
            continue
        if obj.kind == "max" and val > best_value + TOL:
            best_point, best_value = (x, y), val
        if obj.kind == "min" and val < best_value - TOL:
            best_point, best_value = (x, y), val
    return best_point, best_value


# ==========================
#   MÉTODO SIMPLEX
# ==========================

class SimplexTable:
    def __init__(self, obj_coeffs: List[float], constraints: List[Constraint], n_vars: int):
        self.n_vars = n_vars
        self.n_constraints = len(constraints)
        self.table = []
        self.basic_vars = []  # variables básicas
        self.non_basic_vars = []  # variables no básicas
        self.obj_coeffs = obj_coeffs.copy()
        
        # Construir tabla inicial
        self._build_initial_table(constraints)
    
    def _build_initial_table(self, constraints: List[Constraint]):
        """Construye la tabla inicial del simplex"""
        # Agregar variables de holgura/exceso/artificiales
        total_vars = self.n_vars + self.n_constraints
        self.table = np.zeros((self.n_constraints + 1, total_vars + 1))
        
        # Llenar restricciones
        for i, constraint in enumerate(constraints):
            for j in range(self.n_vars):
                self.table[i, j] = constraint.coefficients[j]
            self.table[i, -1] = constraint.rhs  # RHS
            
            # Agregar variable de holgura/exceso
            if constraint.sense == "<=":
                self.table[i, self.n_vars + i] = 1  # variable de holgura
            elif constraint.sense == ">=":
                self.table[i, self.n_vars + i] = -1  # variable de exceso
            # Para "=" se agrega variable artificial
        
        # Fila objetivo
        for j in range(self.n_vars):
            self.table[-1, j] = -self.obj_coeffs[j]  # Negativo para maximización
        
        # Variables básicas iniciales (variables de holgura)
        self.basic_vars = list(range(self.n_vars, total_vars))
        self.non_basic_vars = list(range(self.n_vars))
    
    def print_table(self, iteration: int):
        """Imprime la tabla del simplex"""
        print(f"\n=== Iteración {iteration} ===")
        print("Tabla Simplex:")
        
        # Encabezados
        headers = [f"x{i+1}" for i in range(self.n_vars)]
        headers.extend([f"s{i+1}" for i in range(self.n_constraints)])
        headers.append("RHS")
        
        # Imprimir encabezados
        print("    " + "".join(f"{h:>8}" for h in headers))
        print("    " + "-" * (8 * len(headers)))
        
        # Imprimir filas
        for i in range(self.n_constraints + 1):
            row_label = f"s{i+1}" if i < self.n_constraints else "Z"
            row = f"{row_label:>3} "
            for j in range(len(headers)):
                row += f"{self.table[i, j]:>8.3f}"
            print(row)
    
    def find_pivot_column(self) -> Optional[int]:
        """Encuentra la columna pivote (mayor coeficiente negativo en fila objetivo)"""
        obj_row = self.table[-1, :-1]
        if all(obj_row >= -TOL):
            return None  # Solución óptima
        return np.argmin(obj_row)
    
    def find_pivot_row(self, pivot_col: int) -> Optional[int]:
        """Encuentra la fila pivote usando la regla del cociente mínimo"""
        ratios = []
        for i in range(self.n_constraints):
            if self.table[i, pivot_col] > TOL:
                ratio = self.table[i, -1] / self.table[i, pivot_col]
                ratios.append((ratio, i))
        
        if not ratios:
            return None  # Problema no acotado
        
        return min(ratios)[1]
    
    def pivot(self, pivot_row: int, pivot_col: int):
        """Realiza el pivoteo"""
        pivot_element = self.table[pivot_row, pivot_col]
        
        # Normalizar fila pivote
        self.table[pivot_row, :] /= pivot_element
        
        # Eliminar en otras filas
        for i in range(self.n_constraints + 1):
            if i != pivot_row:
                factor = self.table[i, pivot_col]
                self.table[i, :] -= factor * self.table[pivot_row, :]
        
        # Actualizar variables básicas
        self.basic_vars[pivot_row] = pivot_col
        if pivot_col in self.non_basic_vars:
            self.non_basic_vars.remove(pivot_col)
    
    def get_solution(self) -> Tuple[List[float], float]:
        """Obtiene la solución óptima"""
        solution = [0.0] * self.n_vars
        
        # Variables básicas
        for i, var_idx in enumerate(self.basic_vars):
            if var_idx < self.n_vars:
                solution[var_idx] = self.table[i, -1]
        
        # Valor objetivo
        obj_value = self.table[-1, -1]
        
        return solution, obj_value


def solve_simplex(obj: Objective, constraints: List[Constraint], n_vars: int) -> Tuple[Optional[List[float]], Optional[float], str]:
    """Resuelve usando el método simplex"""
    try:
        table = SimplexTable(obj.coefficients, constraints, n_vars)
        iteration = 0
        max_iterations = 100
        
        print("\n=== Método Simplex ===")
        table.print_table(iteration)
        
        while iteration < max_iterations:
            pivot_col = table.find_pivot_column()
            if pivot_col is None:
                # Solución óptima encontrada
                solution, obj_value = table.get_solution()
                return solution, obj_value, "Óptima"
            
            pivot_row = table.find_pivot_row(pivot_col)
            if pivot_row is None:
                return None, None, "No acotado"
            
            table.pivot(pivot_row, pivot_col)
            iteration += 1
            table.print_table(iteration)
        
        return None, None, "Máximo de iteraciones alcanzado"
    
    except Exception as e:
        return None, None, f"Error: {str(e)}"


def solve_big_m(obj: Objective, constraints: List[Constraint], n_vars: int) -> Tuple[Optional[List[float]], Optional[float], str]:
    """Resuelve usando el método de la Gran M con M=1000 por defecto"""
    return solve_big_m_with_M(obj, constraints, n_vars, 1000)


def solve_big_m_with_M(obj: Objective, constraints: List[Constraint], n_vars: int, M_value: float) -> Tuple[Optional[List[float]], Optional[float], str]:
    """Resuelve usando el método de la Gran M con valor M personalizado"""
    try:
        # Crear tabla con variables artificiales
        table = BigMTable(obj.coefficients, constraints, n_vars, M_value)
        iteration = 0
        max_iterations = 100
        
        print(f"\n=== Método de la Gran M (M = {M_value}) ===")
        table.print_table(iteration)
        
        # Fase 1: Eliminar variables artificiales
        print("\n--- FASE 1: Eliminando variables artificiales ---")
        
        # Primero eliminar términos M de la fila objetivo
        table.eliminate_artificial_vars()
        table.print_table(iteration)
        
        while iteration < max_iterations:
            # Verificar si hay variables artificiales en la base
            artificial_in_base = any(var >= n_vars + len(constraints) for var in table.basic_vars)
            if not artificial_in_base:
                print("Todas las variables artificiales han sido eliminadas de la base.")
                break
                
            pivot_col = table.find_pivot_column_big_m()
            if pivot_col is None:
                print("No se puede encontrar columna pivote para eliminar variables artificiales.")
                break
                
            pivot_row = table.find_pivot_row(pivot_col)
            if pivot_row is None:
                return None, None, "No acotado en Fase 1"
            
            print(f"Pivoteando: fila {pivot_row}, columna {pivot_col}")
            table.pivot(pivot_row, pivot_col)
            iteration += 1
            table.print_table(iteration)
        
        # Verificar si hay variables artificiales con valor > 0
        for i, var_idx in enumerate(table.basic_vars):
            if var_idx >= n_vars + len(constraints) and abs(table.table[i, -1]) > TOL:
                return None, None, "Problema infactible (variables artificiales > 0)"
        
        # Fase 2 eliminada: retornar solución factible encontrada tras Fase 1
        # Construimos la solución actual (factible) y evaluamos Z con la FO original
        solution, _ = table.get_solution()
        obj_value = obj.evaluate(solution)
        return solution, obj_value, "Fase 1 completada (Fase 2 eliminada)"
    
    except Exception as e:
        return None, None, f"Error: {str(e)}"


class BigMTable(SimplexTable):
    def __init__(self, obj_coeffs: List[float], constraints: List[Constraint], n_vars: int, M_value: float = 1000):
        self.n_vars = n_vars
        self.n_constraints = len(constraints)
        self.table = []
        self.basic_vars = []
        self.non_basic_vars = []
        self.obj_coeffs = obj_coeffs.copy()
        self.M = M_value  # Valor de M personalizable
        self.artificial_vars = []  # Lista de índices de variables artificiales
        
        # Construir tabla inicial con Big M
        self._build_big_m_table(constraints)
    
    def _build_big_m_table(self, constraints: List[Constraint]):
        """Construye la tabla inicial del Big M"""
        # Contar variables artificiales necesarias
        n_artificial = sum(1 for c in constraints if c.sense == "=" or c.sense == ">=")
        total_vars = self.n_vars + self.n_constraints + n_artificial
        self.table = np.zeros((self.n_constraints + 1, total_vars + 1))
        
        # Llenar restricciones
        artificial_idx = self.n_vars + self.n_constraints
        self.artificial_vars = []
        
        for i, constraint in enumerate(constraints):
            # Coeficientes de variables originales
            for j in range(self.n_vars):
                self.table[i, j] = constraint.coefficients[j]
            self.table[i, -1] = constraint.rhs
            
            # Agregar variables de holgura/exceso/artificiales
            if constraint.sense == "<=":
                self.table[i, self.n_vars + i] = 1  # variable de holgura
            elif constraint.sense == ">=":
                self.table[i, self.n_vars + i] = -1  # variable de exceso
                self.table[i, artificial_idx] = 1  # variable artificial
                self.artificial_vars.append(artificial_idx)
                artificial_idx += 1
            else:  # constraint.sense == "="
                self.table[i, artificial_idx] = 1  # variable artificial
                self.artificial_vars.append(artificial_idx)
                artificial_idx += 1
        
        # Variables básicas iniciales
        self.basic_vars = []
        artificial_idx = self.n_vars + self.n_constraints
        for i, constraint in enumerate(constraints):
            if constraint.sense == "<=":
                self.basic_vars.append(self.n_vars + i)
            else:
                self.basic_vars.append(artificial_idx)
                artificial_idx += 1
        
        self.non_basic_vars = list(range(self.n_vars))
        
        # Construir fila objetivo con términos M
        self._build_objective_row()
    
    def _build_objective_row(self):
        """Construye la fila objetivo con términos M para variables artificiales"""
        # Inicializar fila objetivo con coeficientes originales (negativos para maximización)
        for j in range(self.n_vars):
            self.table[-1, j] = -self.obj_coeffs[j]
        
        # Agregar términos M para variables artificiales (columnas de variables artificiales)
        for artificial_idx in self.artificial_vars:
            self.table[-1, artificial_idx] = self.M
    
    def clean_objective_row(self):
        """Limpia la fila objetivo de términos M después de Fase 1"""
        # Restaurar fila objetivo original
        for j in range(self.n_vars):
            self.table[-1, j] = -self.obj_coeffs[j]
        
        # Limpiar términos M de variables artificiales
        for artificial_idx in self.artificial_vars:
            self.table[-1, artificial_idx] = 0.0
    
    def find_pivot_column_big_m(self) -> Optional[int]:
        """Encuentra columna pivote para Big M (prioriza variables artificiales)"""
        # Buscar variables artificiales en la base con valor > 0
        for i, var_idx in enumerate(self.basic_vars):
            if var_idx in self.artificial_vars and abs(self.table[i, -1]) > TOL:
                # Buscar columna para sacar variable artificial
                for j in range(self.n_vars):
                    if abs(self.table[i, j]) > TOL:
                        return j
        
        # Si no hay variables artificiales con valor > 0, usar método normal
        obj_row = self.table[-1, :-1]
        if all(obj_row >= -TOL):
            return None
        return np.argmin(obj_row)
    
    def eliminate_artificial_vars(self):
        """Elimina variables artificiales de la fila objetivo usando operaciones de renglones"""
        # Para cada variable artificial en la base, restar M * (su fila) de la fila objetivo
        for i in range(self.n_constraints):
            if self.basic_vars[i] in self.artificial_vars:
                # Restar M * (fila de la variable artificial) de la fila objetivo
                for j in range(self.table.shape[1]):
                    self.table[-1, j] -= self.M * self.table[i, j]
    
    def print_table(self, iteration: int):
        """Imprime la tabla del simplex con información de variables artificiales"""
        print(f"\n=== Iteración {iteration} ===")
        print("Tabla Big M:")
        
        # Encabezados
        headers = [f"x{i+1}" for i in range(self.n_vars)]
        headers.extend([f"s{i+1}" for i in range(self.n_constraints)])
        headers.extend([f"a{i+1}" for i in range(len(self.artificial_vars))])
        headers.append("RHS")
        
        # Imprimir encabezados
        print("    " + "".join(f"{h:>8}" for h in headers))
        print("    " + "-" * (8 * len(headers)))
        
        # Imprimir filas
        for i in range(self.n_constraints + 1):
            if i < self.n_constraints:
                var_type = "s" if self.basic_vars[i] < self.n_vars + self.n_constraints else "a"
                var_num = (self.basic_vars[i] - self.n_vars) + 1 if self.basic_vars[i] < self.n_vars + self.n_constraints else (self.basic_vars[i] - self.n_vars - self.n_constraints) + 1
                row_label = f"{var_type}{var_num}"
            else:
                row_label = "Z"
            
            row = f"{row_label:>3} "
            for j in range(len(headers)):
                row += f"{self.table[i, j]:>8.3f}"
            print(row)
        
        # Mostrar información de variables básicas
        print(f"\nVariables básicas: {[f'x{i+1}' if i < self.n_vars else f's{i-self.n_vars+1}' if i < self.n_vars + self.n_constraints else f'a{i-self.n_vars-self.n_constraints+1}' for i in self.basic_vars]}")
        print(f"Variables artificiales en base: {[i for i in self.basic_vars if i in self.artificial_vars]}")
        
        # Información de depuración
        if iteration == 0:
            print(f"\nInformación de depuración:")
            print(f"Coeficientes objetivo originales: {self.obj_coeffs}")
            print(f"Variables artificiales: {self.artificial_vars}")
            print(f"Valor de M: {self.M}")
            print(f"Fila objetivo (Z): {self.table[-1, :]}")


def read_model_from_input(n_vars: int) -> Tuple[Objective, List[Constraint]]:
    """Lee el modelo desde entrada del usuario"""
    print(f"\n=== Modelo de {n_vars} variables ===")
    kind = input("Tipo de problema ('max' o 'min'): ").strip().lower()
    while kind not in ("max", "min"):
        kind = input("Por favor escriba 'max' o 'min': ").strip().lower()

    print(f"Coeficientes de la función objetivo: Z = c1*x1 + c2*x2 + ... + c{n_vars}*x{n_vars}")
    print("Ingrese para cada variable el signo (+/-) y el valor absoluto del coeficiente.")
    coeffs = []
    for i in range(n_vars):
        while True:
            try:
                signo = input(f"Signo de x{i+1} en Z (+/-): ").strip()
                while signo not in ("+", "-"):
                    signo = input("Por favor ingrese '+' o '-': ").strip()
                valor = float(input(f"Valor |coeficiente| de x{i+1} en Z: ").strip())
                coef = valor if signo == "+" else -valor
                coeffs.append(coef)
                break
            except Exception as e:
                print(f"Entrada inválida: {e}. Intente de nuevo.")
    obj = Objective(kind=kind, coefficients=coeffs)

    add_nonneg = input(f"¿Agregar x1>=0, x2>=0, ..., x{n_vars}>=0 automáticamente? (s/n) [s]: ").strip().lower() or "s"
    constraints: List[Constraint] = []

    m = int(input("Número de restricciones: ").strip())
    print("\nPara cada restricción, ingrese el signo (+/-) y el valor del coeficiente por variable,\nel signo de la restricción (<=, >=, =) y el valor del lado derecho.")

    for i in range(m):
        print(f"\nRestricción {i+1}:")
        while True:
            try:
                coeffs_constraint = []
                for j in range(n_vars):
                    signo = input(f"  Signo de x{j+1} (+/-): ").strip()
                    while signo not in ("+", "-"):
                        signo = input("  Por favor ingrese '+' o '-': ").strip()
                    valor = float(input(f"  Valor |coeficiente| de x{j+1}: ").strip())
                    coef = valor if signo == "+" else -valor
                    coeffs_constraint.append(coef)
                sense = input("  Signo de la restricción (<=, >=, =): ").strip()
                while sense not in ("<=", ">=", "="):
                    sense = input("  Por favor ingrese '<=', '>=' o '=': ").strip()
                c = float(input("  Valor del lado derecho (c): ").strip())
                constraints.append(Constraint(coefficients=coeffs_constraint, sense=sense, rhs=c))
                break
            except Exception as e:
                print(f"Entrada inválida: {e}. Intente de nuevo.")

    if add_nonneg.startswith("s"):
        for i in range(n_vars):
            coeffs_nonneg = [0.0] * n_vars
            coeffs_nonneg[i] = 1.0
            constraints.append(Constraint(coefficients=coeffs_nonneg, sense=">=", rhs=0.0))

    return obj, constraints


def compute_plot_bounds(points: List[Tuple[float, float]], constraints: Optional[List[Constraint]] = None) -> Tuple[float, float, float, float]:
    """Calcula límites de la gráfica considerando vértices e intersecciones con ejes.
    Si hay no negatividad x>=0, y>=0, forzamos límites mínimos en 0.
    """
    xs: List[float] = []
    ys: List[float] = []

    # Agregar puntos conocidos (vértices)
    if points:
        xs.extend([p[0] for p in points])
        ys.extend([p[1] for p in points])

    # Agregar intersecciones con ejes a partir de restricciones (para visualizar líneas)
    has_x_nonneg = False
    has_y_nonneg = False
    if constraints is not None:
        for c in constraints:
            if len(c.coefficients) >= 2:
                a, b = c.coefficients[0], c.coefficients[1]
                if abs(b) > TOL:
                    ys.append(c.rhs / b)
                    xs.append(0.0)
                if abs(a) > TOL:
                    xs.append(c.rhs / a)
                    ys.append(0.0)
                # Detectar x>=0, y>=0 para forzar límites desde 0
                if abs(a - 1.0) <= 1e-9 and abs(b) <= 1e-9 and c.sense == ">=" and abs(c.rhs) <= 1e-9:
                    has_x_nonneg = True
                if abs(b - 1.0) <= 1e-9 and abs(a) <= 1e-9 and c.sense == ">=" and abs(c.rhs) <= 1e-9:
                    has_y_nonneg = True

    # Filtrar no finitos
    xs = [x for x in xs if math.isfinite(x)]
    ys = [y for y in ys if math.isfinite(y)]

    if not xs or not ys:
        # Valores por defecto si no hay puntos
        xmin, xmax, ymin, ymax = -1.0, 10.0, -1.0, 10.0
    else:
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)

    # Forzar límites mínimos en 0 si hay no negatividad
    if has_x_nonneg:
        xmin = max(0.0, xmin)
    if has_y_nonneg:
        ymin = max(0.0, ymin)

    # Padding proporcional
    dx = max(1.0, 0.1 * (abs(xmax - xmin) + 1e-9))
    dy = max(1.0, 0.1 * (abs(ymax - ymin) + 1e-9))

    return xmin - dx, xmax + dx, ymin - dy, ymax + dy

    return xmin - dx, xmax + dx, ymin - dy, ymax + dy


def slack_for_constraint(c: Constraint, x: float, y: float) -> float:
    lhs = c.a * x + c.b * y
    if c.sense == "<=":
        return c.c - lhs
    if c.sense == ">=":
        return lhs - c.c
    return abs(lhs - c.c)


def print_tables_2d(vertices: List[Tuple[float, float]], constraints: List[Constraint], obj: Objective, optimal: Optional[Tuple[Tuple[float, float], float]]):
    """Imprime tablas para método gráfico (2D)"""
    if not vertices:
        return
    # Tabla de evaluación de Z en vértices
    rows = []
    for i, (x, y) in enumerate(vertices, start=1):
        z = obj.evaluate([x, y])
        rows.append((i, x, y, z))

    # Ordenar según objetivo
    reverse = (obj.kind == "max")
    rows_sorted = sorted(rows, key=lambda r: r[3], reverse=reverse)

    # Determinar índice de óptimo
    opt_point = optimal[0] if optimal is not None else None
    def is_optimal_row(r):
        if opt_point is None:
            return False
        return abs(r[1] - opt_point[0]) <= 1e-7 and abs(r[2] - opt_point[1]) <= 1e-7

    print("\n=== Tabla de evaluación de vértices (ordenada por Z) ===")
    header = f"{'#':>3}  {'x':>10}  {'y':>10}  {'Z':>12}  {'*':>1}"
    print(header)
    print("-" * len(header))
    for r in rows_sorted:
        mark = "*" if is_optimal_row(r) else ""
        print(f"{r[0]:>3}  {r[1]:>10.6g}  {r[2]:>10.6g}  {r[3]:>12.6g}  {mark:>1}")

    # Tabla de holguras por restricción para el óptimo
    if opt_point is not None:
        xopt, yopt = opt_point
        print("\n=== Holguras en el óptimo por restricción ===")
        print(f"{'R':>3}  {'a':>8}  {'b':>8}  {'signo':>6}  {'c':>10}  {'holgura':>12}")
        print("-" * 60)
        for i, c in enumerate(constraints, start=1):
            sl = slack_for_constraint_2d(c, xopt, yopt)
            print(f"{i:>3}  {c.coefficients[0]:>8.4g}  {c.coefficients[1]:>8.4g}  {c.sense:>6}  {c.rhs:>10.4g}  {sl:>12.6g}")


def slack_for_constraint_2d(c: Constraint, x: float, y: float) -> float:
    """Calcula holgura para restricción en 2D"""
    lhs = c.coefficients[0] * x + c.coefficients[1] * y
    if c.sense == "<=":
        return c.rhs - lhs
    if c.sense == ">=":
        return lhs - c.rhs
    return abs(lhs - c.rhs)


def plot_solution_2d(constraints: List[Constraint], vertices: List[Tuple[float, float]], optimal: Optional[Tuple[Tuple[float, float], float]], obj: Objective):
    """Grafica solución para método gráfico (2D)"""
    ordered = order_polygon(vertices)
    xmin, xmax, ymin, ymax = compute_plot_bounds(vertices, constraints)

    xs = np.linspace(xmin, xmax, 400)
    plt.figure(figsize=(8, 6))
    ax = plt.gca()
    ax.set_aspect('equal', adjustable='box')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    # Dibujar restricciones
    for idx, c in enumerate(constraints, start=1):
        if abs(c.coefficients[1]) > TOL:
            ys = (c.rhs - c.coefficients[0] * xs) / c.coefficients[1]
            label = f"R{idx}: {c.coefficients[0]:.4g}x + {c.coefficients[1]:.4g}y {c.sense} {c.rhs:.4g}"
            plt.plot(xs, ys, label=label, linewidth=1.2)
        else:
            # línea vertical x = c/a
            if abs(c.coefficients[0]) > TOL:
                xline = c.rhs / c.coefficients[0]
                plt.axvline(x=xline, label=f"R{idx}: {c.coefficients[0]:.4g}x + {c.coefficients[1]:.4g}y {c.sense} {c.rhs:.4g}", linewidth=1.2)

    # Región factible
    if len(ordered) >= 3:
        px = [p[0] for p in ordered] + [ordered[0][0]]
        py = [p[1] for p in ordered] + [ordered[0][1]]
        plt.fill(px, py, alpha=0.2, color="green", label="Región factible")

    # Vértices
    if vertices:
        vx = [p[0] for p in vertices]
        vy = [p[1] for p in vertices]
        plt.scatter(vx, vy, color="black", s=30, zorder=5, label="Vértices")
        # Etiquetas de puntos (índice y coordenadas)
        for idx, (px, py) in enumerate(vertices, start=1):
            plt.annotate(
                f"{idx}: ({px:.3f}, {py:.3f})",
                (px, py),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
            )

    # Óptimo
    if optimal is not None:
        (xopt, yopt), vopt = optimal
        plt.scatter([xopt], [yopt], color="red", s=70, zorder=6, label=f"Óptimo Z={vopt:.4g}")
        plt.annotate(
            f"Óptimo",
            (xopt, yopt),
            textcoords="offset points",
            xytext=(15, 18),
            fontsize=9,
            color="red",
            fontweight="bold",
        )

        # Línea de nivel de la FO por estética
        if abs(obj.coefficients[1]) > TOL:
            ys = (vopt - obj.coefficients[0] * xs) / obj.coefficients[1]
            plt.plot(xs, ys, "r--", linewidth=1.0, alpha=0.7)

    plt.xlim(xmin, xmax)
    plt.ylim(ymin, ymax)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Método Gráfico - Programación Lineal (2 variables)")
    plt.legend(loc="best", fontsize=8)
    ax.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.show()


def show_menu():
    """Muestra el menú principal"""
    print("\n" + "="*50)
    print("    PROGRAMACIÓN LINEAL - MÉTODOS DE SOLUCIÓN")
    print("="*50)
    print("1. Método Gráfico (n variables)")
    print("2. Método Simplex (n variables)")
    print("3. Método de la Gran M (n variables)")
    print("4. Probar Big M (ejemplo)")
    print("5. Salir")
    print("="*50)


def solve_graphical_method():
    """Resuelve usando método gráfico (n variables, grafica 2D)"""
    print("\n=== MÉTODO GRÁFICO (n variables) ===")
    n_vars = int(input("Número de variables: ").strip())
    
    if n_vars < 1:
        print("Error: Debe tener al menos 1 variable.")
        return
    
    obj, constraints = read_model_from_input(n_vars)
    
    # Si hay más de 2 variables, solo podemos evaluar vértices, no graficar
    if n_vars > 2:
        print(f"\nNota: Con {n_vars} variables, no se puede graficar. Solo se evaluarán vértices.")
        solve_high_dimension_graphical(obj, constraints, n_vars)
        return

    vertices = enumerate_vertices_2d(constraints)

    if not vertices:
        print("\nNo se encontraron vértices factibles. Revise las restricciones (posible región vacía o paralelismo).")
        plot_solution_2d(constraints, vertices, None, obj)
        return

    result = optimize_on_vertices_2d(obj, vertices)
    if result is None:
        print("\nNo se pudo determinar un óptimo (¿región vacía?).")
        plot_solution_2d(constraints, vertices, None, obj)
        return

    (xopt, yopt), vopt = result

    print("\n=== Resultado ===")
    print(f"Mejor punto: x = {xopt:.6g}, y = {yopt:.6g}")
    print(f"Valor óptimo Z = {vopt:.6g} ({obj.kind})")

    # Tablas de evaluación
    print_tables_2d(vertices, constraints, obj, result)

    plot_solution_2d(constraints, vertices, result, obj)


def solve_high_dimension_graphical(obj: Objective, constraints: List[Constraint], n_vars: int):
    """Resuelve método gráfico para n>2 variables (solo evaluación de vértices)"""
    print(f"\n=== Evaluación de vértices para {n_vars} variables ===")
    
    # Para n>2, usamos simplex para encontrar la solución
    solution, obj_value, status = solve_simplex(obj, constraints, n_vars)
    
    print(f"\n=== Resultado ===")
    print(f"Estado: {status}")
    
    if solution is not None:
        print("Solución óptima:")
        for i, val in enumerate(solution):
            print(f"  x{i+1} = {val:.6g}")
        print(f"Valor objetivo Z = {obj_value:.6g} ({obj.kind})")
    else:
        print("No se encontró solución óptima.")


def solve_simplex_method():
    """Resuelve usando método simplex (n variables)"""
    print("\n=== MÉTODO SIMPLEX (n variables) ===")
    n_vars = int(input("Número de variables: ").strip())
    
    if n_vars < 1:
        print("Error: Debe tener al menos 1 variable.")
        return
    
    obj, constraints = read_model_from_input(n_vars)
    
    # Resolver con simplex
    solution, obj_value, status = solve_simplex(obj, constraints, n_vars)
    
    print(f"\n=== Resultado ===")
    print(f"Estado: {status}")
    
    if solution is not None:
        print("Solución óptima:")
        for i, val in enumerate(solution):
            print(f"  x{i+1} = {val:.6g}")
        print(f"Valor objetivo Z = {obj_value:.6g} ({obj.kind})")
    else:
        print("No se encontró solución óptima.")


def solve_big_m_method():
    """Resuelve usando método de la Gran M (n variables)"""
    print("\n=== MÉTODO DE LA GRAN M (n variables) ===")
    n_vars = int(input("Número de variables: ").strip())
    
    if n_vars < 1:
        print("Error: Debe tener al menos 1 variable.")
        return
    
    # Preguntar por el valor de M
    print("\nConfiguración del valor M:")
    print("1. Usar valor por defecto (M = 1000)")
    print("2. Definir valor personalizado")
    m_choice = input("Seleccione una opción (1-2): ").strip()
    
    M_value = 1000  # valor por defecto
    if m_choice == "2":
        while True:
            try:
                M_value = float(input("Ingrese el valor de M: ").strip())
                if M_value <= 0:
                    print("Error: M debe ser un número positivo.")
                    continue
                break
            except ValueError:
                print("Error: Ingrese un número válido.")
    
    obj, constraints = read_model_from_input(n_vars)
    
    # Resolver con Big M
    solution, obj_value, status = solve_big_m_with_M(obj, constraints, n_vars, M_value)
    
    print(f"\n=== Resultado ===")
    print(f"Estado: {status}")
    
    if solution is not None:
        print("Solución factible (Fase 1):")
        for i, val in enumerate(solution):
            print(f"  x{i+1} = {val:.6g}")
        print(f"Valor de la función objetivo (con FO original): Z = {obj_value:.6g} ({obj.kind})")
    else:
        print("No se encontró solución factible en Fase 1.")


def test_big_m():
    """Función de prueba para el método Big M"""
    print("\n=== PRUEBA DEL MÉTODO BIG M ===")
    print("Problema de prueba:")
    print("Max Z = 2x1 + 3x2 - 5x3")
    print("Sujeto a:")
    print("  x1 + x2 + x3 = 7")
    print("  2x1 - 5x2 + x3 >= 10")
    print("  x1, x2, x3 >= 0")
    
    # Preguntar por el valor de M
    print("\nConfiguración del valor M:")
    print("1. Usar valor por defecto (M = 1000)")
    print("2. Definir valor personalizado")
    m_choice = input("Seleccione una opción (1-2): ").strip()
    
    M_value = 1000  # valor por defecto
    if m_choice == "2":
        while True:
            try:
                M_value = float(input("Ingrese el valor de M: ").strip())
                if M_value <= 0:
                    print("Error: M debe ser un número positivo.")
                    continue
                break
            except ValueError:
                print("Error: Ingrese un número válido.")
    
    # Crear el problema
    obj = Objective(kind="max", coefficients=[2, 3, -5])
    constraints = [
        Constraint(coefficients=[1, 1, 1], sense="=", rhs=7),
        Constraint(coefficients=[2, -5, 1], sense=">=", rhs=10),
    ]
    
    # Resolver con Big M
    solution, obj_value, status = solve_big_m_with_M(obj, constraints, 3, M_value)
    
    print(f"\n=== RESULTADO DE LA PRUEBA ===")
    print(f"Estado: {status}")
    if solution is not None:
        print(f"Solución: x1 = {solution[0]:.6g}, x2 = {solution[1]:.6g}, x3 = {solution[2]:.6g}")
        print(f"Valor objetivo: Z = {obj_value:.6g}")
    else:
        print("No se encontró solución.")


def main():
    """Función principal con menú"""
    while True:
        show_menu()
        choice = input("Seleccione una opción (1-5): ").strip()
        
        if choice == "1":
            solve_graphical_method()
        elif choice == "2":
            solve_simplex_method()
        elif choice == "3":
            solve_big_m_method()
        elif choice == "4":
            test_big_m()
        elif choice == "5":
            print("\n¡Hasta luego!")
            break
        else:
            print("Opción inválida. Por favor seleccione 1, 2, 3, 4 o 5.")
        
        input("\nPresione Enter para continuar...")


if __name__ == "__main__":
    main()


