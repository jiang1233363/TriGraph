#!/usr/bin/env python3
from __future__ import annotations

"""
轻量 CFG 构图（Python 最小版）
- 节点：语句级（If/For/While/Try 作为块头，普通语句作为语句节点）
- 边：顺序边、分支边（if->then/else 起点、循环体入口与退出）
输出：node_texts, edge_index(torch.LongTensor[2,E])
"""

import ast
from typing import List, Tuple
import torch
from torch_geometric.data import Data


class CFGBuilder:
    def build(self, source_code: str) -> Data:
        tree = ast.parse(source_code)
        node_texts: List[str] = []
        edges: List[Tuple[int, int]] = []

        def add_node(text: str) -> int:
            node_texts.append(text)
            return len(node_texts) - 1

        def stmt_label(n: ast.AST) -> str:
            try:
                return ast.unparse(n)
            except Exception:
                return type(n).__name__

        def build_block(stmts: List[ast.stmt]) -> Tuple[int, int]:
            """返回块的入口与出口节点索引（入口是首语句节点，出口是末语句节点）。
            若为空，创建一个占位 NOP 节点。"""
            if not stmts:
                idx = add_node('NOP')
                return idx, idx
            prev_idx = None
            first_idx = None
            for s in stmts:
                if isinstance(s, ast.If):
                    head = add_node(f"IF {stmt_label(s.test)}")
                    if first_idx is None:
                        first_idx = head
                    if prev_idx is not None:
                        edges.append((prev_idx, head))
                    then_in, then_out = build_block(s.body)
                    edges.append((head, then_in))
                    if s.orelse:
                        else_in, else_out = build_block(s.orelse)
                        edges.append((head, else_in))
                        prev_idx = else_out
                    else:
                        prev_idx = then_out
                elif isinstance(s, (ast.For, ast.While)):
                    cond = 'FOR' if isinstance(s, ast.For) else f"WHILE {stmt_label(s.test) if isinstance(s, ast.While) else ''}"
                    head = add_node(cond)
                    if first_idx is None:
                        first_idx = head
                    if prev_idx is not None:
                        edges.append((prev_idx, head))
                    body_in, body_out = build_block(s.body)
                    edges.append((head, body_in))   # 进入循环
                    edges.append((body_out, head))  # 回边
                    prev_idx = head
                elif isinstance(s, ast.FunctionDef):
                    # 函数定义：创建函数头节点，然后递归处理函数体
                    func_head = add_node(f"def {s.name}(...)")
                    if first_idx is None:
                        first_idx = func_head
                    if prev_idx is not None:
                        edges.append((prev_idx, func_head))
                    # 递归构建函数体的CFG
                    body_in, body_out = build_block(s.body)
                    edges.append((func_head, body_in))
                    prev_idx = body_out
                elif isinstance(s, ast.ClassDef):
                    # 类定义
                    class_head = add_node(f"class {s.name}")
                    if first_idx is None:
                        first_idx = class_head
                    if prev_idx is not None:
                        edges.append((prev_idx, class_head))
                    body_in, body_out = build_block(s.body)
                    edges.append((class_head, body_in))
                    prev_idx = body_out
                elif isinstance(s, ast.Try):
                    # Try语句
                    try_head = add_node("TRY")
                    if first_idx is None:
                        first_idx = try_head
                    if prev_idx is not None:
                        edges.append((prev_idx, try_head))
                    try_in, try_out = build_block(s.body)
                    edges.append((try_head, try_in))
                    last_out = try_out
                    for handler in s.handlers:
                        handler_head = add_node("EXCEPT")
                        edges.append((try_head, handler_head))
                        handler_in, handler_out = build_block(handler.body)
                        edges.append((handler_head, handler_in))
                        last_out = handler_out
                    if s.orelse:
                        else_in, else_out = build_block(s.orelse)
                        edges.append((try_out, else_in))
                        last_out = else_out
                    if s.finalbody:
                        finally_in, finally_out = build_block(s.finalbody)
                        edges.append((last_out, finally_in))
                        prev_idx = finally_out
                    else:
                        prev_idx = last_out
                else:
                    cur = add_node(stmt_label(s))
                    if first_idx is None:
                        first_idx = cur
                    if prev_idx is not None:
                        edges.append((prev_idx, cur))
                    prev_idx = cur
            return first_idx, prev_idx

        entry, exit_ = build_block(tree.body)
        if entry is None:
            idx = add_node('NOP')
            entry = exit_ = idx
        
        # 确保 tensor 输出并验证
        num_nodes = len(node_texts)
        if edges:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
            
            # 🔧 关键修复：验证并过滤无效边
            if edge_index.numel() > 0:
                valid_mask = (edge_index[0] < num_nodes) & (edge_index[1] < num_nodes) & \
                             (edge_index[0] >= 0) & (edge_index[1] >= 0)
                edge_index = edge_index[:, valid_mask]
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        
        return Data(
            num_nodes=num_nodes,
            edge_index=edge_index,
            node_texts=node_texts
        )


def fix_python2_syntax(code: str) -> str:
    """自动修复常见的Python 2语法到Python 3"""
    import re
    
    DEBUG = False  # 设置为True来启用debug输出
    if DEBUG:
        print(f'[DEBUG] Input length: {len(code)}')
    
    # -1. 修复混合tab和空格的缩进问题
    # 统一将tab转换为4个空格
    code = code.expandtabs(4)
    if DEBUG:
        print(f'[DEBUG] After expandtabs: {len(code)}')
    
    # -0.5 特殊处理：asyncio.async() -> asyncio.ensure_future() (在其他async替换之前)
    code = re.sub(r'\basyncio\.async\(', 'asyncio.ensure_future(', code)
    
    # 0. 修复Python 3保留关键字作为参数名/变量名
    # 检查是否有async def（如果有，说明是Python 3代码，不修改await关键字）
    is_python3_async = 'async def' in code or 'async with' in code or 'async for' in code
    
    # async, await 是Python 3的保留字，不能作为参数名
    code = re.sub(r'\bdef\s+(\w+)\s*\(([^)]*)\basync\b([^)]*)\):', 
                  lambda m: f'def {m.group(1)}({m.group(2)}_async_{m.group(3)}):', code)
    if not is_python3_async:
        code = re.sub(r'\bdef\s+(\w+)\s*\(([^)]*)\bawait\b([^)]*)\):', 
                      lambda m: f'def {m.group(1)}({m.group(2)}_await_{m.group(3)}):', code)
    # async/await作为变量名（只在非Python 3 async代码中修改）
    code = re.sub(r'\basync\s*=', '_async_ =', code)
    if not is_python3_async:
        code = re.sub(r'\bawait\s*=', '_await_ =', code)
    code = re.sub(r'\((\s*)async(\s*[,)])', r'(\1_async_\2', code)
    if not is_python3_async:
        code = re.sub(r'\((\s*)await(\s*[,)])', r'(\1_await_\2', code)
    code = re.sub(r'\breturn\s+async\b', 'return _async_', code)
    if not is_python3_async:
        code = re.sub(r'\breturn\s+await\b', 'return _await_', code)
    code = re.sub(r'=\s*async\b(?!\s*=)', '= _async_', code)
    if not is_python3_async:
        code = re.sub(r'=\s*await\b(?!\s*=)', '= _await_', code)
    code = re.sub(r'\basync\.', '_async_.', code)
    if not is_python3_async:
        code = re.sub(r'\bawait\.', '_await_.', code)
    code = re.sub(r'(\bif\s+(?:not\s+)?)async\b', r'\1_async_', code)
    code = re.sub(r'(\bwhile\s+(?:not\s+)?)async\b', r'\1_async_', code)
    code = re.sub(r'(\belif\s+(?:not\s+)?)async\b', r'\1_async_', code)
    code = re.sub(r'(\b(?:and|or)\s+)async\b', r'\1_async_', code)
    if not is_python3_async:
        code = re.sub(r'(\bif\s+(?:not\s+)?)await\b', r'\1_await_', code)
        code = re.sub(r'(\bwhile\s+(?:not\s+)?)await\b', r'\1_await_', code)
        code = re.sub(r'(\belif\s+(?:not\s+)?)await\b', r'\1_await_', code)
        code = re.sub(r'(\b(?:and|or)\s+)await\b', r'\1_await_', code)
    code = re.sub(r'\bfrom\s+async\s+import\b', 'from _async_ import', code)
    if not is_python3_async:
        code = re.sub(r'\bfrom\s+await\s+import\b', 'from _await_ import', code)
    code = re.sub(r'\bimport\s+async\s*$', 'import _async_', code, flags=re.MULTILINE)
    if not is_python3_async:
        code = re.sub(r'\bimport\s+await\s*$', 'import _await_', code, flags=re.MULTILINE)
    
    # 1. 修复不等于运算符 (<> -> !=)
    code = re.sub(r'<>', '!=', code)
    
    # 2. 修复lambda表达式的括号参数 (lambda (x, y): -> lambda x, y:)
    # 处理单层括号的简单情况
    code = re.sub(r'\blambda\s+\(([^)]+)\)\s*:', r'lambda \1:', code)
    
    # 3. 修复函数参数的元组解包 (def func(a, (x, y), b): -> def func(a, _arg_tuple_, b):)
    # Python 3不支持函数参数的元组解包，需要重命名参数
    # 使用多次替换来处理嵌套括号
    def fix_func_tuple_params(match):
        func_name = match.group(1)
        params_part = match.group(2)
        
        # 替换参数列表中的元组: (x, y) -> _arg_tuple_
        counter = [0]
        def replace_tuple(m):
            counter[0] += 1
            return f'_arg_tuple{counter[0]}_'
        
        # 多次替换以处理嵌套
        prev = None
        while prev != params_part:
            prev = params_part
            # 匹配参数位置的元组: 在逗号后、左括号后，或开头
            params_part = re.sub(r'(?:^|(?<=,)|(?<=\())\s*\(([^()]+)\)\s*(?=,|$|\))', 
                               replace_tuple, params_part)
        
        return f'def {func_name}({params_part}):'
    
    # 匹配函数定义，使用贪婪匹配捕获完整参数列表
    code = re.sub(r'\bdef\s+(\w+)\s*\(([^:]+)\):', fix_func_tuple_params, code)
    
    # 4. 修复except语句
    # 修复多个异常类型 - Python 3必须用括号
    # 先尝试匹配多个类型但没有括号的情况
    def fix_except_multiple(code):
        # 匹配 except Type1, Type2, Type3:
        # 以及 except (Type1, Type2), e: 的形式
        # 以及 except Error as (a, b): Python 2元组解包
        lines = code.split('\n')
        result = []
        for line in lines:
            # 特殊处理：except Error as (a, b): -> except Error as _exc_:
            # Python 3不支持except元组解包
            tuple_match = re.match(r'^(\s*except\s+[\w.]+\s+as\s+)\(([^)]+)\)(\s*:.*)$', line)
            if tuple_match:
                # 替换成单个变量名
                result.append(f'{tuple_match.group(1)}_exc_{tuple_match.group(3)}')
                continue
            
            # 检测是否是except语句，支持括号（except后可无空格如except(Type)）
            # 匹配: except + (可能带括号的类型) + 可能的逗号和变量 + 冒号
            match = re.match(r'^(\s*except\s*)(\([^)]+\)|[\w.,\s]+?)(\s*,\s*(\w+))?\s*(:)(.*)$', line)
            if match:
                indent_and_except = match.group(1)
                types_part = match.group(2).strip()
                comma_var = match.group(3)  # ", var" 部分（如果有）
                var_name = match.group(4)   # 变量名（如果有）
                colon = match.group(5)
                rest = match.group(6)
                
                # 情况1: except (Type1, Type2), var:
                # 括号中的类型 + 逗号 + 变量
                if types_part.startswith('(') and types_part.endswith(')') and var_name:
                    # 转换为 except (Type1, Type2) as var:
                    line = f'{indent_and_except}{types_part} as {var_name}{colon}{rest}'
                # 情况2: except Type1, Type2: (不带括号的多个类型，没有变量)
                elif ',' in types_part and not var_name:
                    # 检查是否已经有括号
                    if not types_part.startswith('('):
                        # 检查是否真的是多个类型（通过大写字母判断）
                        parts = [p.strip() for p in types_part.split(',')]
                        # 如果所有部分都可能是类型名（含大写或点号）
                        if all(any(c.isupper() for c in p) or '.' in p for p in parts):
                            line = f'{indent_and_except}({types_part}){colon}{rest}'
                # 情况3: except Type, var: (单个类型 + 变量)
                elif var_name and ',' not in types_part:
                    # 转换为 except Type as var:
                    line = f'{indent_and_except}{types_part} as {var_name}{colon}{rest}'
                # 情况4: except Type1, Type2, var: (多个类型 + 变量，无括号)
                elif ',' in types_part and var_name:
                    # 转换为 except (Type1, Type2) as var:
                    line = f'{indent_and_except}({types_part}) as {var_name}{colon}{rest}'
            result.append(line)
        return '\n'.join(result)
    
    code = fix_except_multiple(code)
    
    # 5. 修复raise语句
    # raise Exception, msg -> raise Exception(msg)
    # 支持复杂类型：thread.error, obj[0], module.Class等
    code = re.sub(r'\braise\s+([\w.\[\]]+)\s*,\s*([^,\n]+)$', r'raise \1(\2)', code, flags=re.MULTILINE)
    # raise exc_type, exc_value, exc_tb -> raise exc_value.with_traceback(exc_tb)
    code = re.sub(r'\braise\s+([^,\n]+)\s*,\s*([^,\n]+)\s*,\s*([^,\n]+)', r'raise \2.with_traceback(\3)', code)
    
    # 6. 修复xrange -> range
    code = re.sub(r'\bxrange\b', 'range', code)
    
    # 6. 修复字典方法
    code = re.sub(r'\.iteritems\(\)', '.items()', code)
    code = re.sub(r'\.iterkeys\(\)', '.keys()', code)
    code = re.sub(r'\.itervalues\(\)', '.values()', code)
    # 修复 dict.has_key(key) -> key in dict (支持下标访问和属性混合)
    # 匹配: obj.has_key(), obj.attr.has_key(), obj[x].has_key(), obj[x].attr.has_key()
    code = re.sub(r'(\w+(?:(?:\.\w+|\[[^\]]+\]))+)\.has_key\s*\(\s*([^,)]+)\s*\)', r'\2 in \1', code)
    
    # 7. 移除Unicode字面量前缀 u"string" 和 ur"string"
    code = re.sub(r'\bur(["\'])', r'r\1', code)  # ur"..." -> r"..."
    code = re.sub(r'\bu(["\'])', r'\1', code)     # u"..." -> "..."
    
    # 8. 修复exec和print语句 (Python 2 -> Python 3)
    # exec语句：exec code -> exec(code)
    # 处理各种形式：exec 'str', exec var, exec code in globals()
    # 使用逐行处理避免跨行问题
    lines = code.split('\n')
    exec_fixed_lines = []
    for line in lines:
        # 跳过注释和已经是函数形式的
        if line.lstrip().startswith('#') or 'exec(' in line:
            exec_fixed_lines.append(line)
            continue
        
        # 匹配: exec <非括号开始的表达式>
        # 确保exec是单独的关键字（前面是空白或行首）
        match = re.search(r'^(\s*)exec\s+(?!\()(.+)$', line)
        if match:
            indent = match.group(1)
            content = match.group(2)
            exec_fixed_lines.append(f'{indent}exec({content})')
        else:
            exec_fixed_lines.append(line)
    code = '\n'.join(exec_fixed_lines)
    # print语句：已在后面统一处理
    
    # 9. 智能修复backticks `expr` -> repr(expr)
    # 保护docstring中的backticks（它们是格式标记），只转换代码中的
    def fix_backticks(code):
        # 临时移除docstring
        docstrings = []
        def save_docstring(match):
            docstrings.append(match.group(0))
            return f'___DOCSTRING_{len(docstrings)-1}___'
        
        # 保存所有docstring (三引号)
        code_temp = re.sub(r'""".*?"""', save_docstring, code, flags=re.DOTALL)
        code_temp = re.sub(r"'''.*?'''", save_docstring, code_temp, flags=re.DOTALL)
        
        # 现在转换backticks
        code_temp = re.sub(r'`([^`]+)`', r'repr(\1)', code_temp)
        
        # 恢复docstring
        for i, ds in enumerate(docstrings):
            code_temp = code_temp.replace(f'___DOCSTRING_{i}___', ds)
        
        return code_temp
    
    code = fix_backticks(code)
    if DEBUG:
        print(f'[DEBUG] After fix_backticks: {len(code)}')
    
    # 修复print语句（Python 2 -> Python 3）
    # 需要避免：
    # 1. 在字符串内部修改print（如docstring中的"print something"）
    # 2. 修改已经是Python 3语法的print()调用
    # 3. 修改注释中的print
    
    def is_in_string(line, pos):
        """检查给定位置是否在字符串内部"""
        # 简单实现：检查print关键字之前的引号数量
        before = line[:pos]
        # 统计未转义的引号
        double_quotes = 0
        single_quotes = 0
        i = 0
        while i < len(before):
            if before[i] == '\\':
                i += 2  # 跳过转义字符
                continue
            if before[i] == '"':
                double_quotes += 1
            elif before[i] == "'":
                single_quotes += 1
            i += 1
        # 如果引号数量为奇数，说明在字符串内
        return (double_quotes % 2 == 1) or (single_quotes % 2 == 1)
    
    def fix_print_statements(code):
        """更精确地修复Python 2的print语句 - 跳过字符串内容"""
        import re as re_inner
        
        if DEBUG:
            print(f'[DEBUG] fix_print_statements input: {len(code)} chars, {len(code.split(chr(10)))} lines')
        
        lines = code.split('\n')
        result = []
        in_multiline_string = None  # 跟踪三引号字符串
        
        for line_num, line in enumerate(lines):
            if DEBUG:
                print(f'[DEBUG] Line {line_num}: in_multi={in_multiline_string}, line={repr(line[:60])}...')
            # 检查是否在多行字符串中
            if in_multiline_string:
                if in_multiline_string in line:
                    in_multiline_string = None  # 多行字符串结束
                    if DEBUG:
                        print(f'[DEBUG]   -> End multiline, appending')
                result.append(line)
                continue
            
            # 跳过注释行
            stripped = line.lstrip()
            if stripped.startswith('#'):
                result.append(line)
                continue
            
            # 移除行尾注释来分析（智能：排除字符串内的#）
            comment_part = ''
            line_without_comment = line
            
            # 找第一个不在字符串内的#
            in_string = False
            string_char = None
            for idx, char in enumerate(line):
                if char in ('"', "'") and (idx == 0 or line[idx-1] != '\\'):
                    if not in_string:
                        in_string = True
                        string_char = char
                    elif char == string_char:
                        in_string = False
                        string_char = None
                elif char == '#' and not in_string:
                    comment_part = line[idx:]
                    line_without_comment = line[:idx]
                    break
            
            # 0. 修复 print >>file 语法
            match = re_inner.search(r'(\s*)\bprint\s*>>\s*(\w+(?:\.\w+)*)\s*(?:,\s*(.*))?$', line_without_comment)
            if match and not is_in_string(line_without_comment, match.start()):
                before_print = line_without_comment[:match.start()]
                indent = match.group(1)
                file_var = match.group(2)
                content = match.group(3) if match.group(3) else ''
                
                if content.strip():
                    open_count = content.count('(') + content.count('[') + content.count('{')
                    close_count = content.count(')') + content.count(']') + content.count('}')
                    
                    if open_count == close_count:
                        result.append(f'{before_print}{indent}print({content}, file={file_var}){comment_part}')
                    else:
                        result.append(line)
                else:
                    result.append(f'{before_print}{indent}print(file={file_var}){comment_part}')
                continue
            
            # 1. 匹配单独的print语句（无参数）
            match = re_inner.search(r'(\s*)\bprint\s*$', line_without_comment)
            if match and '>>' not in line_without_comment and not is_in_string(line_without_comment, match.start()):
                before_print = line_without_comment[:match.start()]
                indent = match.group(1)
                result.append(f'{before_print}{indent}print(){comment_part}')
                continue
            
            # 2. 匹配print语句（带参数）- 排除print >>语法和续行符和赋值
            # 排除赋值：print = something
            if re_inner.search(r'\bprint\s*=', line_without_comment):
                result.append(line)
                continue
            
            match = re_inner.search(r'(\s*)\bprint\s+(?!>>)([^(\s].*?)$', line_without_comment)
            if match and not is_in_string(line_without_comment, match.start()):
                before_print = line_without_comment[:match.start()]
                indent = match.group(1)
                content = match.group(2)
                # 检查括号是否未闭合（例如：print 'text'.format( ）
                open_count = content.count('(') + content.count('[') + content.count('{')
                close_count = content.count(')') + content.count(']') + content.count('}')
                if open_count != close_count:
                    # 括号未闭合，可能是多行，跳过
                    result.append(line)
                    continue
                if not content.strip().startswith('('):
                    trailing_semicolon = ''
                    if content.rstrip().endswith(';'):
                        content = content.rstrip()[:-1]
                        trailing_semicolon = ';'
                    # 处理尾逗号（Python 2中print语句的尾逗号抑制换行）
                    end_param = ''
                    if content.rstrip().endswith(','):
                        content = content.rstrip()[:-1].rstrip()
                        end_param = ', end=" "'
                    result.append(f'{before_print}{indent}print({content}{end_param}){trailing_semicolon}{comment_part}')
                    continue
            
            # 3. 现在检查是否开始多行字符串（在print检查之后）
            if '"""' in line:
                in_multiline_string = '"""'
                count = line.count('"""')
                if DEBUG:
                    print(f'[DEBUG]   -> Found """, count={count}')
                if count == 2:  # 单行docstring
                    in_multiline_string = None
                    if DEBUG:
                        print(f'[DEBUG]   -> Single-line docstring, reset in_multi')
                result.append(line)
                if DEBUG:
                    print(f'[DEBUG]   -> Appending and continue')
                continue
            if "'''" in line:
                in_multiline_string = "'''"
                if line.count("'''") == 2:
                    in_multiline_string = None
                result.append(line)
                continue
            
            if DEBUG:
                print(f'[DEBUG]   -> No match, appending line')
            result.append(line)
        
        if DEBUG:
            print(f'[DEBUG] Result has {len(result)} lines')
        return '\n'.join(result)
    
    code = fix_print_statements(code)
    if DEBUG:
        print(f'[DEBUG] After fix_print_statements: {len(code)}')
        if len(code) < 100:
            print(f'[DEBUG] Code content: {repr(code)}')
    
    # 修复Python 2的八进制字面量 (0123 -> 0o123)
    # 必须是0后面跟至少一个数字，且不能只是单个0
    # 使用负向后顾断言，避免误匹配小数点、科学计数法、以及字符串转义序列
    # 例如：0.05, 1e-06, "\033" 都不应该被修改
    code = re.sub(r'(?<!\\)(?<!\.)(?<!\d)(?<!e-)(?<!e\+)(?<!E-)(?<!E\+)\b0([1-7][0-7]*)\b(?!\.)', r'0o\1', code)
    
    # 修复long类型 (123L -> 123, 0x123L -> 0x123, 4l -> 4)
    # 支持十进制、十六进制、八进制，大小写L/l
    code = re.sub(r'\b(0[xX][0-9a-fA-F]+|0[oO][0-7]+|\d+)[lL]\b', r'\1', code)
    
    # 修复无效的转义序列 - 精确识别并修复
    # Python 3有效的转义序列: \n \r \t \b \f \v \0 \\ \' \" \a \x \N \u \U
    # 其他的如 \- \ \/ \+ \* \= 等都是无效的
    def fix_invalid_escapes(code):
        """准确修复无效转义序列 - 使用逐字符扫描"""
        import re as re_inner
        
        def find_strings(code):
            """准确找到所有字符串的位置"""
            strings = []
            i = 0
            while i < len(code):
                # 检查前缀
                prefix = ''
                prefix_start = i
                while i < len(code) and code[i] in 'urUfFbBrR':
                    prefix += code[i]
                    i += 1
                
                if i >= len(code):
                    break
                
                # 检查引号
                if code[i:i+3] in ('"""', "'''"):
                    quote = code[i:i+3]
                    start = prefix_start
                    i += 3
                    content_start = i
                    # 找结束的三引号
                    while i < len(code):
                        if code[i:i+3] == quote:
                            content_end = i
                            i += 3
                            strings.append((start, i, prefix, quote, code[content_start:content_end]))
                            break
                        elif code[i] == '\\' and i+1 < len(code):
                            i += 2
                        else:
                            i += 1
                elif code[i] in ('"', "'"):
                    quote = code[i]
                    start = prefix_start
                    i += 1
                    content_start = i
                    # 找结束引号
                    while i < len(code):
                        if code[i] == quote:
                            content_end = i
                            i += 1
                            strings.append((start, i, prefix, quote, code[content_start:content_end]))
                            break
                        elif code[i] == '\\' and i+1 < len(code):
                            i += 2
                        else:
                            i += 1
                else:
                    if not prefix:
                        i += 1
                    else:
                        i = prefix_start + 1
            
            return strings
        
        strings = find_strings(code)
        if not strings:
            return code
        
        # 从后向前替换
        result = code
        for start, end, prefix, quote, content in reversed(strings):
            if 'r' in prefix.lower():
                continue
            
            valid_escapes = r'[nrtbfv0\\\'\"axNuU]'
            escape_pattern = r'\\(.)'
            has_invalid = False
            
            for esc_match in re_inner.finditer(escape_pattern, content):
                char_after_backslash = esc_match.group(1)
                if not re_inner.match(valid_escapes, char_after_backslash):
                    has_invalid = True
                    break
            
            if has_invalid:
                new_string = 'r' + result[start:end]
                result = result[:start] + new_string + result[end:]
        
        return result
    
    code = fix_invalid_escapes(code)
    
    # 修复generator expression的括号问题
    # 1. 删除generator expression作为唯一参数时的尾随逗号: any(x for x in y,) -> any(x for x in y)
    # 模式需要匹配 "in func(...)" 或 "in variable" 后的逗号
    code = re.sub(r'(\bin\s+\S+(?:\([^)]+\))?),(\s*\))', r'\1\2', code, flags=re.DOTALL)
    
    # 2. generator expression后面还有其他参数时添加括号: func(x for x in y, z) -> func((x for x in y), z)
    # 注释掉：这个正则表达式太贪婪，会错误匹配列表推导式中的函数调用，如 range(0, i)
    # def add_parens_to_gen(match):
    #     before = match.group(1)  # 函数名和开括号
    #     gen_expr = match.group(2)  # generator expression
    #     after = match.group(3)  # 逗号和后续参数
    #     return f"{before}({gen_expr}){after}"
    # 
    # code = re.sub(r'(\w+\s*\()([^()]*\bfor\s+[^)]+\s+in\s+[^,)]+)(,\s*[^)]+\))', add_parens_to_gen, code)
    
    # 修复Lambda和函数参数的元组解包（Python 3不支持）
    # lambda (x, y): ... -> lambda x_y: ...
    # def func((x, y)): ... -> def func(x_y): ...
    def fix_tuple_params(code):
        """修复Lambda和函数参数的元组解包"""
        lines = code.split('\n')
        result = []
        for line in lines:
            # 修复lambda元组参数: lambda (x, y): -> lambda args:
            # 匹配: lambda 后面跟着 (参数列表):
            if 'lambda' in line:
                # lambda (x): -> lambda x:
                line = re.sub(r'\blambda\s*\(([^)]+)\)\s*:', lambda m: f"lambda {m.group(1).replace(',', '_').replace(' ', '')}: # tuple param", line)
            
            # 修复函数定义中的元组参数: def func((x, y)): -> def func(xy):
            if 'def ' in line:
                # def func((x, y), z): -> def func(_xy_, z):
                def replace_tuple_param(match):
                    func_name = match.group(1)
                    params = match.group(2)
                    # 找出括号内的元组参数
                    new_params = re.sub(r'\(([^)]+)\)', lambda m: '_' + m.group(1).replace(',', '_').replace(' ', '') + '_', params)
                    return f'def {func_name}({new_params}):'
                line = re.sub(r'\bdef\s+(\w+)\s*\(([^:]+)\):', replace_tuple_param, line)
            
            result.append(line)
        return '\n'.join(result)
    
    code = fix_tuple_params(code)
    
    # 修复未终止的字符串（通常是因为行尾的多余引号）
    # 检测: """text"""" 或 '''text''''
    lines = code.split('\n')
    fixed_lines = []
    for line in lines:
        # 修复行尾多余的引号: """text"""" -> """text"""
        line = re.sub(r'("""[^"]*""")"+\s*$', r'\1', line)
        line = re.sub(r"('''[^']*''')'+\s*$", r'\1', line)
        # 修复: "text"" -> "text"
        line = re.sub(r'("[^"]*")"+\s*$', r'\1', line)
        line = re.sub(r"('[^']*')'+\s*$", r'\1', line)
        fixed_lines.append(line)
    code = '\n'.join(fixed_lines)
    
    return code

def build_cfg_graph(source_code: str) -> Data:
    """构建CFG图的便捷函数（自动修复Python 2语法）"""
    import ast
    
    # 尝试1: 原始代码
    try:
        tree = ast.parse(source_code)
        builder = CFGBuilder()
        return builder.build(source_code)
    except (SyntaxError, TabError, IndentationError):
        pass
    
    # 尝试2: 使用fix_python2_syntax
    try:
        fixed_code = fix_python2_syntax(source_code)
        tree = ast.parse(fixed_code)
        builder = CFGBuilder()
        return builder.build(fixed_code)
    except (SyntaxError, TabError, IndentationError):
        pass
    
    # 尝试3: 更激进的缩进修复
    try:
        code = source_code.expandtabs(4)
        lines = code.split('\n')
        normalized_lines = []
        for line in lines:
            stripped = line.lstrip()
            if stripped:
                leading_spaces = len(line) - len(stripped)
                indent_level = leading_spaces // 4
                normalized_line = ' ' * (indent_level * 4) + stripped
                normalized_lines.append(normalized_line)
            else:
                normalized_lines.append(line)
        code = '\n'.join(normalized_lines)
        code = fix_python2_syntax(code)
        tree = ast.parse(code)
        builder = CFGBuilder()
        return builder.build(code)
    except (SyntaxError, TabError, IndentationError):
        pass
    
    # 所有尝试都失败，使用原始代码抛出异常
    builder = CFGBuilder()
    return builder.build(source_code)



