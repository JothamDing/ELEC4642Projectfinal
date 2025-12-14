#!/usr/bin/env python3
"""
通用图片下载器 - 使用 icrawler 库
支持从 Google、Bing、Baidu 多个搜索引擎批量下载
可自定义搜索关键词
"""

import os
from icrawler.builtin import GoogleImageCrawler, BingImageCrawler, BaiduImageCrawler
import time
import argparse
import re

def download_images(
    search_engine='google',
    max_num=100,
    output_dir=None,
    min_size=(512, 512),
    keyword='anime character'
):
    """
    下载指定关键词的图片
    
    参数:
        search_engine: 搜索引擎 ('google', 'bing', 'baidu')
        max_num: 最大下载数量
        output_dir: 输出目录（None则自动根据关键词生成）
        min_size: 最小图片尺寸 (宽, 高)
        keyword: 搜索关键词
    """
    
    # 如果没有指定输出目录，根据关键词自动生成
    if output_dir is None:
        # 将关键词转换为有效的文件夹名
        safe_name = re.sub(r'[^\w\s-]', '', keyword).strip().replace(' ', '_')[:50]
        output_dir = f"{safe_name}_images"
    
    # 创建输出目录
    current_dir = os.getcwd()
    target_folder = os.path.join(current_dir, output_dir)
    os.makedirs(target_folder, exist_ok=True)
    
    print("=" * 60)
    print("🎯 通用图片下载器 (icrawler)")
    print("=" * 60)
    print(f"🔍 搜索引擎: {search_engine}")
    print(f"🔍 搜索关键词: {keyword}")
    print(f"🎯 目标数量: {max_num}")
    print(f"📁 输出目录: {target_folder}")
    print(f"📐 最小尺寸: {min_size[0]}x{min_size[1]}")
    print("=" * 60)
    print()
    
    try:
        # 根据搜索引擎选择爬虫
        if search_engine.lower() == 'google':
            crawler = GoogleImageCrawler(
                storage={'root_dir': target_folder},
                downloader_threads=4,
                log_level='INFO'
            )
        elif search_engine.lower() == 'bing':
            crawler = BingImageCrawler(
                storage={'root_dir': target_folder},
                downloader_threads=4,
                log_level='INFO'
            )
        elif search_engine.lower() == 'baidu':
            crawler = BaiduImageCrawler(
                storage={'root_dir': target_folder},
                downloader_threads=4,
                log_level='INFO'
            )
        else:
            print(f"❌ 不支持的搜索引擎: {search_engine}")
            return
        
        print(f"🚀 开始从 {search_engine.upper()} 下载图片...")
        print()
        
        # 开始爬取
        crawler.crawl(
            keyword=keyword,
            max_num=max_num,
            min_size=min_size,
            file_idx_offset='auto'
        )
        
        # 统计实际下载数量
        downloaded_files = os.listdir(target_folder)
        image_files = [f for f in downloaded_files if f.lower().endswith(
            ('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp')
        )]
        
        print()
        print("=" * 60)
        print(f"✅ 下载完成！")
        print(f"📊 实际下载: {len(image_files)} 张图片")
        print(f"📁 保存位置: {target_folder}")
        print("=" * 60)
        
    except Exception as e:
        print(f"❌ 下载出错: {e}")
        import traceback
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description='通用图片批量下载器')
    
    parser.add_argument(
        'keyword',
        type=str,
        help='搜索关键词（必填）'
    )
    
    parser.add_argument(
        '--engine',
        type=str,
        default='google',
        choices=['google', 'bing', 'baidu'],
        help='搜索引擎 (默认: google)'
    )
    
    parser.add_argument(
        '--limit',
        type=int,
        default=100,
        help='最大下载数量 (默认: 100)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='输出目录 (默认: 根据关键词自动生成)'
    )
    
    parser.add_argument(
        '--min-width',
        type=int,
        default=512,
        help='最小图片宽度 (默认: 512)'
    )
    
    parser.add_argument(
        '--min-height',
        type=int,
        default=512,
        help='最小图片高度 (默认: 512)'
    )
    
    args = parser.parse_args()
    
    download_images(
        keyword=args.keyword,
        search_engine=args.engine,
        max_num=args.limit,
        output_dir=args.output,
        min_size=(args.min_width, args.min_height)
    )


if __name__ == '__main__':
    main()
