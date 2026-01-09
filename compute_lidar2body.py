#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
计算并输出 lidar -> body 的齐次变换矩阵（4x4）、平移向量和平移对应的四元数以及 Euler 角。

注意矩阵乘法顺序：已知 lidar2imu (将点从 lidar 坐标系变换到 imu)
和 imu2body (将点从 imu 坐标系变换到 body)。点的复合变换为：
    p_body = imu2body * (lidar2imu * p_lidar)
因此整体变换矩阵应为：
    lidar2body = imu2body * lidar2imu

可选参数 --ros 会尝试用 ROS2 发布一次 Transform（需要 rclpy, tf2_ros）。

用法：
    python3 compute_lidar2body.py         # 只打印结果
    python3 compute_lidar2body.py --ros   # 如果有 ROS2 环境，会发布一次 TF 名称为 "lidar2body"

"""

import sys
import argparse
import math

import numpy as np

# 给定矩阵：注意输入是按行列式文本给出，这里直接 hard-code
lidar2imu = None

imu2body = None


def parse_transfer_file(path: str) -> dict:
    """解析 transfer.txt 文件，返回一个 name->4x4 矩阵的字典。

    支持的块名（不区分大小写）：
      lidar_imu, imu_body, lidar2_lidar, lidar3_lidar, lidar4_lidar
    另外对常见拼写错误（如 ldiar4_lidar）做容错处理。
    """
    mats = {}
    with open(path, "r") as f:
        lines = [ln.rstrip() for ln in f]

    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln == "":
            i += 1
            continue
        # header line
        header = ln.split()[0].lower()
        # collect next up to 4 non-empty lines (some blocks like 'offset' may be a single line)
        block = []
        j = i + 1
        while j < len(lines) and len(block) < 4:
            if lines[j].strip() != "":
                block.append(lines[j].strip())
            j += 1

        if len(block) > 0:
            # try parse as 4x4 matrix if there are 4 rows with 4 numbers each
            try:
                rows = [[float(x) for x in row.split()] for row in block]
                if len(rows) == 4 and all(len(r) == 4 for r in rows):
                    mat = np.array(rows, dtype=float)
                    # normalize header typos
                    if header == "ldiar4_lidar":
                        header = "lidar4_lidar"
                    mats[header] = mat
                else:
                    # try single-line 3-number vector (for offset)
                    if len(rows) >= 1 and len(rows[0]) == 3:
                        vec = np.array(rows[0], dtype=float)
                        mats[header] = vec
            except Exception:
                # ignore parse errors for this block
                pass

        i = j
    return mats


def write_set_t_to_transfer(path: str, t: np.ndarray):
    """把 offset 写入 transfer 文件：存在则覆盖对应块，不存在则追加到文件末尾。

    t: 长度为 3 的数组或可转换为 3 个数的序列
    """
    try:
        with open(path, "r") as f:
            lines = [ln.rstrip() for ln in f]
    except Exception:
        # 如果文件无法读取，则尝试创建新文件
        lines = []

    # 查找以 set-t 开头的 header 行（忽略大小写）；兼容旧名 'offset'
    idx = None
    for i, ln in enumerate(lines):
        if ln.strip() == "":
            continue
        h = ln.split()[0].lower()
        if h == "set-t" or h == "offset":
            idx = i
            break

    t_line = f"{float(t[0]):.12f} {float(t[1]):.12f} {float(t[2]):.12f}"

    if idx is None:
        # append
        if len(lines) > 0 and lines[-1].strip() != "":
            lines.append("")
        lines.append("set-t")
        lines.append(t_line)
    else:
        # replace following non-empty lines until next blank or next header with the single t_line
        # find start of block (idx+1) and end
        start = idx + 1
        end = start
        while end < len(lines) and lines[end].strip() == "":
            end += 1
        # now end is either first non-empty after header or beyond; we'll replace the next non-empty line(s)
        # find first non-empty after start
        k = start
        while k < len(lines) and lines[k].strip() == "":
            k += 1
        if k < len(lines):
            # replace that line and remove subsequent non-empty lines up to next blank or header
            # find the end of this block
            m = k + 1
            while m < len(lines) and lines[m].strip() != "":
                m += 1
            # replace lines[k:m] with single t_line
            lines[k:m] = [t_line]
        else:
            # header exists but no following content
            # insert t_line after header
            lines.insert(start, t_line)

    # 写回文件
    try:
        with open(path, "w") as f:
            for ln in lines:
                f.write(ln + "\n")
    except Exception as e:
        print("Failed to write set-t to transfer file:", e)


def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a.dot(b)


def rotmat_to_quaternion(R: np.ndarray) -> np.ndarray:
    """从 3x3 旋转矩阵返回四元数 [x, y, z, w]（注意顺序为 x,y,z,w）。
    使用数值稳定的算法。
    """
    # 确保是 float
    M = np.array(R, dtype=float, copy=False)
    if M.shape != (3, 3):
        raise ValueError("Rotation matrix must be 3x3")

    trace = M[0, 0] + M[1, 1] + M[2, 2]
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (M[2, 1] - M[1, 2]) * s
        y = (M[0, 2] - M[2, 0]) * s
        z = (M[1, 0] - M[0, 1]) * s
    else:
        # 找到最大的对角元
        if M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
            s = 2.0 * math.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2])
            x = 0.25 * s
            y = (M[0, 1] + M[1, 0]) / s
            z = (M[0, 2] + M[2, 0]) / s
            w = (M[2, 1] - M[1, 2]) / s
        elif M[1, 1] > M[2, 2]:
            s = 2.0 * math.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2])
            x = (M[0, 1] + M[1, 0]) / s
            y = 0.25 * s
            z = (M[1, 2] + M[2, 1]) / s
            w = (M[0, 2] - M[2, 0]) / s
        else:
            s = 2.0 * math.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1])
            x = (M[0, 2] + M[2, 0]) / s
            y = (M[1, 2] + M[2, 1]) / s
            z = 0.25 * s
            w = (M[1, 0] - M[0, 1]) / s

    q = np.array([x, y, z, w], dtype=float)
    # 归一化
    q = q / np.linalg.norm(q)
    return q


def rotmat_to_euler_z_y_x(R: np.ndarray) -> np.ndarray:
    """从 3x3 旋转矩阵提取 roll, pitch, yaw（采用 Z-Y-X 顺序，即 R = Rz(yaw)*Ry(pitch)*Rx(roll)）。
    返回 (roll, pitch, yaw) （单位：弧度）。

    说明：这里的提取遵循常见的 ZYX（yaw-pitch-roll）顺序。
    计算公式参考：
      sy = sqrt(R00^2 + R10^2)
      roll  = atan2(R21, R22)
      pitch = atan2(-R20, sy)
      yaw   = atan2(R10, R00)
    当 sy 很小时（万向节锁）使用简化处理。
    """
    M = np.array(R, dtype=float, copy=False)
    if M.shape != (3, 3):
        raise ValueError("Rotation matrix must be 3x3")

    sy = math.sqrt(M[0, 0] * M[0, 0] + M[1, 0] * M[1, 0])
    singular = sy < 1e-6

    if not singular:
        roll = math.atan2(M[2, 1], M[2, 2])
        pitch = math.atan2(-M[2, 0], sy)
        yaw = math.atan2(M[1, 0], M[0, 0])
    else:
        # 发生万向节锁时的处理
        roll = math.atan2(-M[1, 2], M[1, 1])
        pitch = math.atan2(-M[2, 0], sy)
        yaw = 0.0

    return np.array([roll, pitch, yaw], dtype=float)


def print_transform(T: np.ndarray, out_lines: list = None, title: str = "lidar2body"):
    """打印并（可选）把格式化文本追加到 out_lines 列表供写文件使用。

    参数:
        T: 4x4 变换矩阵
        out_lines: 可选 list[str]，会把输出追加到该列表
        title: 输出标题（例如 'lidar_body'）
    """
    R = T[0:3, 0:3]
    t = T[0:3, 3]
    q = rotmat_to_quaternion(R)
    rpy = rotmat_to_euler_z_y_x(R)
    rpy_deg = np.degrees(rpy)

    np.set_printoptions(precision=12, suppress=True)
    header = f"{title} (4x4):"
    print(header)
    print(T)
    print("\ntranslation (x, y, z):")
    print(t)

    # 打印度数行一次（不重复）
    print("\nroll, pitch, yaw (degrees):")
    print(rpy_deg)

    if out_lines is not None:
        out_lines.append(header)
        out_lines.append(np.array2string(T, precision=12, suppress_small=True))
    out_lines.append("\ntranslation (x, y, z):")
    out_lines.append(np.array2string(t, precision=12, suppress_small=True))
    # 写入度数行一次
    out_lines.append("\nroll, pitch, yaw (degrees):")
    out_lines.append(np.array2string(rpy_deg, precision=12, suppress_small=True))


def try_publish_ros(T: np.ndarray, parent_frame="body", child_frame="lidar"):
    try:
        import rclpy
        from geometry_msgs.msg import TransformStamped
        from tf2_ros import TransformBroadcaster
        from builtin_interfaces.msg import Time
    except Exception as e:
        print("ROS2 not available or missing packages; cannot publish TF:\n", e)
        return

    # 构建 quaternion
    R = T[0:3, 0:3]
    t = T[0:3, 3]
    q = rotmat_to_quaternion(R)

    # 初始化 node 并发布一次
    rclpy.init()
    node = rclpy.create_node("lidar2body_single_publisher")
    br = TransformBroadcaster(node)

    ts = TransformStamped()
    ts.header.stamp = node.get_clock().now().to_msg()
    ts.header.frame_id = parent_frame
    ts.child_frame_id = child_frame
    ts.transform.translation.x = float(t[0])
    ts.transform.translation.y = float(t[1])
    ts.transform.translation.z = float(t[2])
    ts.transform.rotation.x = float(q[0])
    ts.transform.rotation.y = float(q[1])
    ts.transform.rotation.z = float(q[2])
    ts.transform.rotation.w = float(q[3])

    br.sendTransform(ts)
    # 给出短暂时间让 TF 被传递
    rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()
    # published


def extract_rpy_xyz_from_T(T: np.ndarray):
    """从 4x4 变换矩阵提取 roll,pitch,yaw（度）和 x,y,z（米）。

    返回 (rpy_deg, t)；rpy_deg 为长度 3 的 numpy 数组（度），t 为长度 3 的 numpy 数组（米）。
    """
    R = T[0:3, 0:3]
    t = T[0:3, 3]
    rpy = rotmat_to_euler_z_y_x(R)
    rpy_deg = np.degrees(rpy)
    return rpy_deg, t


def update_mid360_config(config_path: str, title_to_ip: dict, transforms: dict):
    """把 transforms 中的变换写入 MID360_config.json 中对应 ip 的 extrinsic_parameter。

    transforms: dict mapping title -> 4x4 numpy array
    title_to_ip: dict mapping title -> ip string

    写入规则：
      - roll, pitch, yaw 写入度数（float）
      - x,y,z 写入毫米整数（round(t * 1000) -> int），以保持原配置格式
    """
    try:
        import json

        with open(config_path, "r") as f:
            cfg = json.load(f)
    except Exception as e:
        print("Failed to load MID360 config:", e)
        return

    if "lidar_configs" not in cfg:
        print("MID360 config missing 'lidar_configs' list; skipping update.")
        return

    # build ip -> (rpy_deg, t) map from provided transforms
    ip_updates = {}
    for title, ip in title_to_ip.items():
        if title in transforms:
            rpy_deg, t = extract_rpy_xyz_from_T(transforms[title])
            ip_updates[ip] = (rpy_deg, t)

    if not ip_updates:
        print("No matching transforms to update MID360 config.")
        return

    # update lidar_configs entries
    changed = False
    for entry in cfg.get("lidar_configs", []):
        ip = entry.get("ip")
        if ip in ip_updates:
            rpy_deg, t = ip_updates[ip]
            extr = entry.setdefault("extrinsic_parameter", {})
            # roll, pitch, yaw as floats (degrees)
            extr["roll"] = float(rpy_deg[0])
            extr["pitch"] = float(rpy_deg[1])
            extr["yaw"] = float(rpy_deg[2])
            # x,y,z in millimeters as integers (round)
            extr["x"] = int(round(float(t[0]) * 1000.0))
            extr["y"] = int(round(float(t[1]) * 1000.0))
            extr["z"] = int(round(float(t[2]) * 1000.0))
            changed = True

    if changed:
        try:
            import json

            with open(config_path, "w") as f:
                json.dump(cfg, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print("Failed to write MID360 config:", e)
    # end update_mid360_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ros", action="store_true", help="如果有 ROS2 环境，则发布一次 TF"
    )
    parser.add_argument(
        "--parent", default="body", help="ROS TF parent frame (默认: body)"
    )
    parser.add_argument(
        "--child", default="lidar", help="ROS TF child frame (默认: lidar)"
    )
    parser.add_argument(
        "--transfer",
        default="/workspace/transfer_tf/transfer.txt",
        help="transfer 文件路径，默认: /workspace/transfer_tf/transfer.txt",
    )
    parser.add_argument(
        "--config",
        help="（别名）transfer 文件路径的别名，等价于 --transfer",
    )
    parser.add_argument(
        "--out",
        default="/workspace/transfer_tf/output.txt",
        help="结果输出文件路径，默认: /workspace/transfer_tf/output.txt",
    )
    parser.add_argument(
        "--offset",
        nargs="+",
        help="可选：手动设置 lidar_body 的平移 T (x y z)，或使用 'auto' 来采用 transfer.txt 中计算得到的平移；例如 --offset 1 2 3 或 --offset auto",
    )
    # 兼容历史参数名 --set-t
    parser.add_argument(
        "--set-t",
        dest="offset",
        nargs="+",
        help="(兼容) 手动设置 lidar_body 的平移 T (x y z)，等同于 --offset",
    )
    args = parser.parse_args()

    # 兼容 --config 作为 --transfer 的别名
    if getattr(args, "config", None):
        args.transfer = args.config

    # 读取 transfer 文件（如果存在），否则使用脚本内联矩阵（如果有）
    mats = {}
    try:
        mats = parse_transfer_file(args.transfer)
    except Exception as e:
        print("Could not read transfer file:", e)

    # 提取 lidar2imu 和 imu2body（安全地使用 dict.get 避免未赋值的本地变量）
    lidar2imu = mats.get("lidar_imu", None)
    imu2body = mats.get("imu_body", None)

    if lidar2imu is None or imu2body is None:
        print("Error: transfer file must contain 'lidar_imu' and 'imu_body' blocks.")
        return

    # 组合变换：点变换顺序： p_body = imu2body * (lidar2imu * p_lidar)
    # 因此整体变换矩阵为 lidar2body = imu2body * lidar2imu
    lidar_body = matmul(imu2body, lidar2imu)
    out_lines = []

    # 将计算得到的平移作为基线（computed translation）
    computed_T = np.array(lidar_body[0:3, 3], dtype=float)

    # 解析 offset（偏移量）的来源，优先级：命令行 --offset/--set-t > transfer 文件中的 set-t 或 offset > 默认为 [0,0,0]
    offset_vec = np.zeros(3, dtype=float)

    # 如果命令行给了 --offset/--set-t
    if args.offset is not None:
        if len(args.offset) == 1 and args.offset[0].lower() == "auto":
            # 'auto' 表示不改变 offset（保持为默认或文件中的值，如果文件中存在后面会覆盖）
            pass
        else:
            try:
                vals = [float(x) for x in args.offset[:3]]
                offset_vec = np.array(vals, dtype=float)
            except Exception:
                print(
                    "Invalid --offset arguments; expecting three numbers or 'auto'. Using offset = [0,0,0]."
                )

    # 如果命令行没有提供 offset，则尝试从 transfer 文件读取 set-t 或 offset
    if args.offset is None:
        try:
            if "set-t" in mats:
                vec = np.array(mats["set-t"], dtype=float)
                if vec.size == 3:
                    offset_vec = vec
            elif "offset" in mats:
                vec = np.array(mats["offset"], dtype=float)
                if vec.size == 3:
                    offset_vec = vec
        except Exception:
            pass

    # final translation = computed_T + offset_vec（将 offset 作为增量应用）
    final_T = computed_T + offset_vec
    lidar_body[0:3, 3] = final_T

    # 使用的 offset 已被应用到 final_T

    print("\n=== lidar_body ===")
    print_transform(lidar_body, out_lines=out_lines, title="lidar_body")
    # 打印并写入最终 T
    # 输出最终平移
    print("\nT (x, y, z):")
    print(final_T)
    out_lines.append("\nT (x, y, z):")
    out_lines.append(np.array2string(final_T, precision=12, suppress_small=True))

    # 把 offset（而非 final_T）写回 transfer 文件（覆盖或追加 set-t 块），把偏移量持久化
    try:
        write_set_t_to_transfer(args.transfer, offset_vec)
    except Exception as e:
        print("Failed to update set-t in transfer file:", e)
    # 收集变换矩阵以便后续写入 MID360 配置
    transforms = {}
    transforms["lidar_body"] = lidar_body

    # 处理额外的 lidar_i 到 lidar 的变换（例如 lidar2_lidar）并将其转换到 body
    for key in ["lidar2_lidar", "lidar3_lidar", "lidar4_lidar"]:
        if key in mats:
            mat = mats[key]
            # 如果 mat 表示从 lidar_i -> lidar， 那么 lidar_i -> body = lidar_body * (lidar_i -> lidar)
            lidar_i_body = matmul(lidar_body, mat)
            title = f"{key.replace('_', '')}_body"
            print(f"\n=== {title} ===")
            print_transform(lidar_i_body, out_lines=out_lines, title=title)
            transforms[title] = lidar_i_body

    # 更新 MID360_config.json 中的 extrinsic_parameter（根据计算结果写入对应 IP）
    try:
        title_to_ip = {
            "lidar_body": "192.168.1.101",
            "lidar2lidar_body": "192.168.1.102",
            "lidar3lidar_body": "192.168.1.103",
            "lidar4lidar_body": "192.168.1.104",
        }
        mid360_path = "/workspace/transfer_tf/MID360_config.json"
        update_mid360_config(mid360_path, title_to_ip, transforms)
    except Exception as e:
        print("Failed to update MID360 config:", e)

    if args.ros:
        # 发布 lidar -> body 的变换（parent: body, child: lidar，或由用户通过 --parent/--child 覆盖）
        try_publish_ros(lidar_body, parent_frame=args.parent, child_frame=args.child)

    # 将输出写入文件（如果提供了路径）
    try:
        with open(args.out, "w") as fo:
            fo.write("\n\n".join(out_lines))
    except Exception as e:
        print("Failed to write output file:", e)


if __name__ == "__main__":
    main()
